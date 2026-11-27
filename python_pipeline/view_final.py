import plotly.graph_objects as go
import numpy as np

def read_ply(filename):
    print(f"Loading {filename}...")
    with open(filename, 'r') as f:
        lines = f.readlines()
    # Find header end
    idx = next(i for i, line in enumerate(lines) if "end_header" in line)
    # Extract X, Y, Z
    points = []
    for line in lines[idx+1:]:
        parts = line.split()
        if len(parts) >= 3:
            points.append([float(parts[0]), float(parts[1]), float(parts[2])])
    return np.array(points)

if __name__ == "__main__":
    # 1. Load the two pieces we just aligned
    # We load them separately to color them differently
    p1 = read_ply("front.ply")
    
    # We need to run the alignment math one last time for the viewer 
    # OR just load the 'final_statue.ply' if you prefer.
    # Here, let's just load the final combined result for simplicity:
    final_points = read_ply("final_statue.ply")
    
    # To differentiate, we'll split the array back into the two original counts
    split_idx = len(p1)
    front_part = final_points[:split_idx]
    side_part = final_points[split_idx:]

    print("Launching interactive browser view...")

    fig = go.Figure()

    # Add the Front piece in Blue
    fig.add_trace(go.Scatter3d(
        x=front_part[:,0], y=front_part[:,1], z=front_part[:,2],
        mode='markers',
        marker=dict(size=2, color='blue', opacity=0.7),
        name='Front Piece (Target)'
    ))

    # Add the Side piece in Red
    fig.add_trace(go.Scatter3d(
        x=side_part[:,0], y=side_part[:,1], z=side_part[:,2],
        mode='markers',
        marker=dict(size=2, color='red', opacity=0.7),
        name='Side Piece (Aligned)'
    ))

    fig.update_layout(
        title="Stitched Statue: Front (Blue) + Side (Red)",
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Z',
            aspectmode='data' # This keeps the statue's proportions correct
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )

    fig.show()