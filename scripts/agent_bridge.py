import bpy
import sys
import os

# Dynamically add synthclaw package path to Blender's Python sys.path
package_path = os.environ.get("SYNTHCLAW_PACKAGE_PATH")
if package_path and package_path not in sys.path:
    sys.path.append(package_path)

from synthclaw.blender.device import configure_render_engine
from synthclaw.blender.compositor import ensure_composite_node
from synthclaw.blender.nodes import update_value_nodes


def main():
    """
    Agent Bridge: Reads parameters from CLI, updates Value Nodes, sets engine, and renders.
    """
    # Parse CLI arguments
    try:
        args = sys.argv[sys.argv.index("--") + 1:]
    except ValueError:
        print("[SynthClaw] No parameters provided via CLI.")
        args = []
    
    # Parse key=value pairs
    params = {}
    for a in args:
        if '=' in a:
            try:
                k, v = a.split('=', 1)
                params[k] = float(v)
            except ValueError:
                print(f"[SynthClaw] Warning: Could not parse value for '{a}', skipping")
                continue
    
    # STEP 1: Set render engine FIRST (before any modifications)
    configure_render_engine()
    ensure_composite_node(bpy.context.scene)
    
    # STEP 2: Update Value Nodes
    updated_nodes = update_value_nodes(params)
    
    # Print summary
    print(f"[SynthClaw] Updated {len(updated_nodes)} nodes:")
    for name, val in updated_nodes:
        print(f"  - {name}: {val}")
    
    print(f"[SynthClaw] Ready to render with {bpy.context.scene.render.engine}...")


if __name__ == "__main__":
    main()
