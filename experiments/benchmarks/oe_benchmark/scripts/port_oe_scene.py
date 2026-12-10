"""
Blender headless script to port OE_Logo_BAT/scenes/oe_logo_demo.blend (Blender 2.9 + BAT)
to Blender 5.0+ with:
  1. Native Blender 5.0 Geometry Nodes instancing (Poisson Disk, random Z rotation, random 180-deg X flip)
     driven by an exposed integer Seed socket on Plane's GeometryNodes modifier.
  2. Four named ShaderNodeValue material parameters on Material.002 (OE_logo_3D):
       - Logo_Roughness      (default 0.545, range [0.15, 0.85])
       - Logo_Noise_Scale    (default 6.4,   range [2.0, 40.0])
       - Logo_Bump_Strength  (default 0.0,   range [0.0, 0.25])
       - Logo_Color_Mix      (default 0.042, range [0.0, 0.40])
  3. BAT-free binary foreground mask export via Shader AOV ('OE_Mask') routed to
     Compositor File Output ('masks/'), compatible with both EEVEE and Cycles in a single pass.

Usage:
  blender -b assets/oe_logo_demo_original.blend -P scripts/port_oe_scene.py -- \
    assets/oe_logo_demo.blend assets/scene_metadata.json
"""

import json
import math
import os
import sys
import bpy


PARAMETER_SPECS = {
    "Table_Brightness": {
        "default": 0.0,
        "min": -0.35,
        "max": 0.35,
        "description": "Brightness offset applied to the tabletop surface texture (Material.001).",
    },
    "Table_Contrast": {
        "default": 0.0,
        "min": -0.40,
        "max": 0.60,
        "description": "Contrast adjustment applied to the tabletop surface texture (Material.001).",
    },
    "Table_Roughness": {
        "default": 0.50,
        "min": 0.10,
        "max": 0.95,
        "description": "Specular roughness of the tabletop Principled BSDF (Material.001).",
    },
    "Table_Grain_Strength": {
        "default": 0.0,
        "min": 0.0,
        "max": 0.30,
        "description": "Fine micro-surface grain bump strength on the tabletop (Material.001).",
    },
    "Logo_Roughness": {
        "default": 0.545,
        "min": 0.15,
        "max": 0.85,
        "description": "Surface roughness of the 3D-printed OE logo Principled BSDF (Material.002).",
    },
    "Logo_Bump_Strength": {
        "default": 0.0,
        "min": 0.0,
        "max": 0.25,
        "description": "Micro-surface bump irregularity strength on the OE logo (Material.002).",
    },
    "Logo_Color_Mix": {
        "default": 0.042,
        "min": 0.0,
        "max": 0.40,
        "description": "Blend factor mixing procedural color-variation noise into the OE logo shader (Material.002).",
    },
}


def rebuild_geometry_nodes():
    """Replace Blender 2.9 legacy undefined Geometry Nodes with Blender 5.0 native nodes."""
    plane = bpy.data.objects["Plane"]
    oe_logo = bpy.data.objects["OE_logo_3D"]
    oe_mat = bpy.data.materials["Material.002"]

    # Normalize Plane scale into mesh vertices so Geometry Nodes works in true meters
    plane_sx, plane_sy, plane_sz = plane.scale
    for v in plane.data.vertices:
        v.co.x *= plane_sx
        v.co.y *= plane_sy
        v.co.z *= plane_sz
    plane.scale = (1.0, 1.0, 1.0)
    plane.data.update()

    # Bake OE_logo_3D scale into mesh vertices and center X/Y with bottom at Z=0
    lsx, lsy, lsz = oe_logo.scale
    xs, ys, zs = [], [], []
    for v in oe_logo.data.vertices:
        v.co.x *= lsx
        v.co.y *= lsy
        v.co.z *= lsz
        xs.append(v.co.x)
        ys.append(v.co.y)
        zs.append(v.co.z)
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    min_z = min(zs)
    for v in oe_logo.data.vertices:
        v.co.x -= cx
        v.co.y -= cy
        v.co.z -= min_z
    oe_logo.scale = (1.0, 1.0, 1.0)
    oe_logo.location = (0.0, 0.0, -0.5)
    oe_logo.data.update()

    mod = plane.modifiers.get("GeometryNodes")
    if mod is None:
        mod = plane.modifiers.new(name="GeometryNodes", type="NODES")

    # Create a clean GeometryNodeTree
    ng = bpy.data.node_groups.new(name="OE_Logo_Scatter", type="GeometryNodeTree")
    mod.node_group = ng

    # Define interface sockets (Blender 4.0+/5.0 API)
    ng.interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    seed_sock = ng.interface.new_socket(name="Seed", in_out="INPUT", socket_type="NodeSocketInt")
    seed_sock.default_value = 0
    seed_sock.min_value = 0
    seed_sock.max_value = 1000000

    density_sock = ng.interface.new_socket(name="Density", in_out="INPUT", socket_type="NodeSocketFloat")
    density_sock.default_value = 95.0
    density_sock.min_value = 10.0
    density_sock.max_value = 300.0

    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = ng.nodes
    links = ng.links

    group_in = nodes.new("NodeGroupInput")
    group_in.location = (-800, 0)

    group_out = nodes.new("NodeGroupOutput")
    group_out.location = (800, 0)

    # Distribute points with Poisson Disk so 4cm OE logos do not overlap
    dist = nodes.new("GeometryNodeDistributePointsOnFaces")
    dist.distribute_method = "POISSON"
    dist.location = (-500, 150)
    dist.inputs["Distance Min"].default_value = 0.055
    dist.inputs["Density Factor"].default_value = 1.0

    # Object Info for OE_logo_3D (keep local scale/dimensions, reset location to origin)
    obj_info = nodes.new("GeometryNodeObjectInfo")
    obj_info.location = (-500, -180)
    obj_info.transform_space = "ORIGINAL"
    obj_info.inputs["Object"].default_value = oe_logo
    obj_info.inputs["As Instance"].default_value = True

    # Random Z rotation [0, 2*pi]
    rand_z = nodes.new("FunctionNodeRandomValue")
    rand_z.data_type = "FLOAT"
    rand_z.location = (-500, -400)
    rand_z.inputs["Min"].default_value = 0.0
    rand_z.inputs["Max"].default_value = 2.0 * math.pi

    # Random X flip (0 or pi, matching original_render_frames.py)
    rand_flip_bool = nodes.new("FunctionNodeRandomValue")
    rand_flip_bool.data_type = "BOOLEAN"
    rand_flip_bool.location = (-500, -600)
    rand_flip_bool.inputs["Probability"].default_value = 0.5

    flip_mult = nodes.new("ShaderNodeMath")
    flip_mult.operation = "MULTIPLY"
    flip_mult.location = (-280, -600)
    flip_mult.inputs[1].default_value = math.pi

    combine_rot = nodes.new("ShaderNodeCombineXYZ")
    combine_rot.location = (-100, -450)

    # Offset Z slightly (+0.0038m) so flipped logos sit cleanly above the plane
    z_offset_mult = nodes.new("ShaderNodeMath")
    z_offset_mult.operation = "MULTIPLY"
    z_offset_mult.location = (-280, -760)
    z_offset_mult.inputs[1].default_value = 0.0075

    combine_offset = nodes.new("ShaderNodeCombineXYZ")
    combine_offset.location = (-100, -760)

    set_pos = nodes.new("GeometryNodeSetPosition")
    set_pos.location = (-180, 150)

    # Instance on points
    inst = nodes.new("GeometryNodeInstanceOnPoints")
    inst.location = (120, 100)

    # Realize instances + explicitly ensure Material.002 is assigned for Shader AOV consistency
    realize = nodes.new("GeometryNodeRealizeInstances")
    realize.location = (320, 100)

    set_mat = nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (480, 100)
    set_mat.inputs["Material"].default_value = oe_mat

    join = nodes.new("GeometryNodeJoinGeometry")
    join.location = (640, 0)

    # Wire links
    links.new(group_in.outputs["Geometry"], dist.inputs["Mesh"])
    links.new(group_in.outputs["Seed"], dist.inputs["Seed"])
    links.new(group_in.outputs["Density"], dist.inputs["Density Max"])

    links.new(group_in.outputs["Seed"], rand_z.inputs["Seed"])
    links.new(group_in.outputs["Seed"], rand_flip_bool.inputs["Seed"])
    links.new(rand_flip_bool.outputs["Value"], flip_mult.inputs[0])
    links.new(flip_mult.outputs["Value"], combine_rot.inputs["X"])
    links.new(rand_z.outputs["Value"], combine_rot.inputs["Z"])

    links.new(rand_flip_bool.outputs["Value"], z_offset_mult.inputs[0])
    links.new(z_offset_mult.outputs["Value"], combine_offset.inputs["Z"])

    links.new(dist.outputs["Points"], set_pos.inputs["Geometry"])
    links.new(combine_offset.outputs["Vector"], set_pos.inputs["Offset"])

    links.new(set_pos.outputs["Geometry"], inst.inputs["Points"])
    links.new(obj_info.outputs["Geometry"], inst.inputs["Instance"])
    links.new(combine_rot.outputs["Vector"], inst.inputs["Rotation"])

    links.new(inst.outputs["Instances"], realize.inputs["Geometry"])
    links.new(realize.outputs["Geometry"], set_mat.inputs["Geometry"])

    links.new(group_in.outputs["Geometry"], join.inputs["Geometry"])
    links.new(set_mat.outputs["Geometry"], join.inputs["Geometry"])
    links.new(join.outputs["Geometry"], group_out.inputs["Geometry"])

    # Hide master OE_logo_3D from render (only instanced copies on plane are rendered)
    oe_logo.hide_render = True
    oe_logo.hide_viewport = True

    # Find exact modifier socket identifiers and initialize their values on the modifier
    seed_identifier = None
    density_identifier = None
    for item in ng.interface.items_tree:
        if item.name == "Seed" and item.in_out == "INPUT":
            seed_identifier = item.identifier
        elif item.name == "Density" and item.in_out == "INPUT":
            density_identifier = item.identifier

    if seed_identifier is not None:
        mod[seed_identifier] = 1
    if density_identifier is not None:
        mod[density_identifier] = 95.0

    return seed_identifier


def expose_logo_material_parameters():
    """Wire 7 named scene-wide Value Nodes into Material.001 (table) and Material.002 (logo) + OE_Mask AOV."""
    mat_logo = bpy.data.materials["Material.002"]
    mat_plane = bpy.data.materials["Material.001"]

    # --- Material.002 (OE Logo) ---
    nodes = mat_logo.node_tree.nodes
    links = mat_logo.node_tree.links

    principled = nodes["Principled BSDF"]
    noise_0 = nodes["Noise Texture"]
    mix_1 = nodes["Mix Shader.001"]

    # Logo_Roughness -> Principled BSDF.Roughness
    v_rough = nodes.new("ShaderNodeValue")
    v_rough.name = "Logo_Roughness"
    v_rough.label = "Logo_Roughness"
    v_rough.location = (-600, 200)
    v_rough.outputs[0].default_value = PARAMETER_SPECS["Logo_Roughness"]["default"]
    links.new(v_rough.outputs[0], principled.inputs["Roughness"])

    # Logo_Bump_Strength -> Bump.Strength -> Principled BSDF.Normal
    v_bump = nodes.new("ShaderNodeValue")
    v_bump.name = "Logo_Bump_Strength"
    v_bump.label = "Logo_Bump_Strength"
    v_bump.location = (-600, -50)
    v_bump.outputs[0].default_value = PARAMETER_SPECS["Logo_Bump_Strength"]["default"]

    bump = nodes.new("ShaderNodeBump")
    bump.location = (-350, -50)
    bump.inputs["Distance"].default_value = 0.002
    links.new(v_bump.outputs[0], bump.inputs["Strength"])
    links.new(noise_0.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], principled.inputs["Normal"])

    # Logo_Color_Mix -> Mix Shader.001.Fac
    v_mix = nodes.new("ShaderNodeValue")
    v_mix.name = "Logo_Color_Mix"
    v_mix.label = "Logo_Color_Mix"
    v_mix.location = (-200, 350)
    v_mix.outputs[0].default_value = PARAMETER_SPECS["Logo_Color_Mix"]["default"]
    links.new(v_mix.outputs[0], mix_1.inputs["Fac"])

    # Shader AOV 'OE_Mask' = 1.0 on Logo material
    aov_logo = nodes.new("ShaderNodeOutputAOV")
    aov_logo.aov_name = "OE_Mask"
    aov_logo.location = (300, -250)
    aov_logo.inputs["Value"].default_value = 1.0

    # --- Material.001 (Tabletop Plane) ---
    p_nodes = mat_plane.node_tree.nodes
    p_links = mat_plane.node_tree.links

    p_principled = p_nodes["Principled BSDF"]
    p_img_tex = p_nodes["Image Texture"]

    # Table_Brightness & Table_Contrast via Bright/Contrast node between Image Texture and Base Color
    bc = p_nodes.new("ShaderNodeBrightContrast")
    bc.location = (-200, 220)
    p_links.new(p_img_tex.outputs["Color"], bc.inputs["Color"])
    p_links.new(bc.outputs["Color"], p_principled.inputs["Base Color"])

    v_tb = p_nodes.new("ShaderNodeValue")
    v_tb.name = "Table_Brightness"
    v_tb.label = "Table_Brightness"
    v_tb.location = (-450, 280)
    v_tb.outputs[0].default_value = PARAMETER_SPECS["Table_Brightness"]["default"]
    p_links.new(v_tb.outputs[0], bc.inputs["Bright"])

    v_tc = p_nodes.new("ShaderNodeValue")
    v_tc.name = "Table_Contrast"
    v_tc.label = "Table_Contrast"
    v_tc.location = (-450, 140)
    v_tc.outputs[0].default_value = PARAMETER_SPECS["Table_Contrast"]["default"]
    p_links.new(v_tc.outputs[0], bc.inputs["Contrast"])

    # Table_Roughness -> Principled BSDF.Roughness
    v_tr = p_nodes.new("ShaderNodeValue")
    v_tr.name = "Table_Roughness"
    v_tr.label = "Table_Roughness"
    v_tr.location = (-450, 0)
    v_tr.outputs[0].default_value = PARAMETER_SPECS["Table_Roughness"]["default"]
    p_links.new(v_tr.outputs[0], p_principled.inputs["Roughness"])

    # Table_Grain_Strength -> Fine Noise Texture -> Bump -> Principled BSDF.Normal
    t_noise = p_nodes.new("ShaderNodeTexNoise")
    t_noise.location = (-650, -180)
    t_noise.inputs["Scale"].default_value = 40.0
    t_noise.inputs["Detail"].default_value = 8.0
    t_noise.inputs["Roughness"].default_value = 0.65

    v_tg = p_nodes.new("ShaderNodeValue")
    v_tg.name = "Table_Grain_Strength"
    v_tg.label = "Table_Grain_Strength"
    v_tg.location = (-450, -140)
    v_tg.outputs[0].default_value = PARAMETER_SPECS["Table_Grain_Strength"]["default"]

    t_bump = p_nodes.new("ShaderNodeBump")
    t_bump.location = (-220, -160)
    t_bump.inputs["Distance"].default_value = 0.0015
    p_links.new(v_tg.outputs[0], t_bump.inputs["Strength"])
    p_links.new(t_noise.outputs["Fac"], t_bump.inputs["Height"])
    p_links.new(t_bump.outputs["Normal"], p_principled.inputs["Normal"])

    # Shader AOV 'OE_Mask' = 0.0 on Plane material
    aov_plane = p_nodes.new("ShaderNodeOutputAOV")
    aov_plane.aov_name = "OE_Mask"
    aov_plane.location = (300, -250)
    aov_plane.inputs["Value"].default_value = 0.0


def setup_mask_compositor():
    """Enable OE_Mask View Layer AOV and route it to Compositor File Output ('masks/')."""
    scene = bpy.context.scene
    view_layer = scene.view_layers[0]

    # Register AOV on the View Layer
    existing = [a for a in view_layer.aovs if a.name == "OE_Mask"]
    if not existing:
        aov = view_layer.aovs.add()
        aov.name = "OE_Mask"
        aov.type = "VALUE"

    # Build Blender 5.0 Compositor node group
    scene.use_nodes = True
    if scene.compositing_node_group is None:
        comp_ng = bpy.data.node_groups.new(name="OE_Compositor", type="CompositorNodeTree")
        scene.compositing_node_group = comp_ng
    else:
        comp_ng = scene.compositing_node_group

    comp_ng.nodes.clear()
    # Ensure Group Output socket exists
    if not any(i.in_out == "OUTPUT" for i in comp_ng.interface.items_tree):
        comp_ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")

    nodes = comp_ng.nodes
    links = comp_ng.links

    rl = nodes.new("CompositorNodeRLayers")
    rl.location = (-300, 0)

    out_node = nodes.new("NodeGroupOutput")
    out_node.location = (250, 120)
    links.new(rl.outputs["Image"], out_node.inputs[0])

    # File Output node for binary masks (SynthClaw compositor.py routes this to output_dir/masks/{i}.png)
    mask_out = nodes.new("CompositorNodeOutputFile")
    mask_out.name = "Masks"
    mask_out.label = "Masks"
    mask_out.location = (250, -140)
    if hasattr(mask_out.format, "media_type"):
        mask_out.format.media_type = "IMAGE"
    mask_out.format.file_format = "PNG"
    mask_out.format.color_mode = "BW"
    mask_out.format.color_depth = "8"
    if hasattr(mask_out, "file_name"):
        mask_out.file_name = ""
    if hasattr(mask_out, "directory"):
        mask_out.directory = "//masks"
    else:
        mask_out.base_path = "//masks"

    if hasattr(mask_out, "file_output_items"):
        if not mask_out.file_output_items:
            mask_out.file_output_items.new("FLOAT", "0")
    else:
        if not mask_out.file_slots:
            mask_out.file_slots.new("0")

    links.new(rl.outputs["OE_Mask"], mask_out.inputs[0])


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    out_blend = os.path.abspath(args[0])
    out_meta = os.path.abspath(args[1])

    seed_socket_id = rebuild_geometry_nodes()
    expose_logo_material_parameters()
    setup_mask_compositor()

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 640
    scene.render.resolution_y = 360
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    # Pack all external resources and save ported blend
    bpy.ops.file.pack_all()
    os.makedirs(os.path.dirname(out_blend), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=out_blend)

    metadata = {
        "source_scene": "ABC-iRobotics/OE_Logo_BAT/scenes/oe_logo_demo.blend",
        "blender_version": bpy.app.version_string,
        "default_engine": scene.render.engine,
        "geometry_nodes_modifier": {
            "object": "Plane",
            "modifier": "GeometryNodes",
            "seed_socket": seed_socket_id,
        },
        "mask_aov": {
            "name": "OE_Mask",
            "compositor_subfolder": "masks",
            "foreground_material": "Material.002",
            "background_material": "Material.001",
        },
        "parameters": PARAMETER_SPECS,
    }

    with open(out_meta, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[Port] Saved ported Blender 5.0 scene to {out_blend}")
    print(f"[Port] Saved scene metadata to {out_meta} (seed_socket={seed_socket_id})")


if __name__ == "__main__":
    main()
