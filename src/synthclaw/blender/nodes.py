import bpy


def update_value_nodes(params: dict) -> list[tuple[str, float]]:
    """
    Update named Value Nodes across all materials based on a parameter dictionary.
    """
    if not params:
        return []

    updated_nodes = []
    found_keys = set()

    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue

        nodes = mat.node_tree.nodes
        for key, val in params.items():
            if key in nodes and nodes[key].type == 'VALUE':
                try:
                    nodes[key].outputs[0].default_value = float(val)
                    updated_nodes.append((key, float(val)))
                    found_keys.add(key)
                    print(f"[SynthClaw] Updated Node '{key}' to {val}")
                except Exception as e:
                    print(f"[SynthClaw] Error updating node '{key}': {e}")

    missing_nodes = [k for k in params if k not in found_keys]
    if missing_nodes:
        print(f"[SynthClaw] Warning: Nodes not found: {', '.join(missing_nodes)}")

    return updated_nodes
