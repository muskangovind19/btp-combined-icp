import plotly.graph_objects as go

def read_ply_file(filename):
    print(f"Reading {filename}...")
    with open(filename, 'r') as f:
        lines = f.readlines()
    
    # Find where the file header ends so we can start reading the math
    end_header_idx = 0
    for i, line in enumerate(lines):
        if line.strip() == "end_header":
            end_header_idx = i
            break
            
    # Extract the x, y, and z coordinates
    x, y, z = [], [], []
    for line in lines[end_header_idx + 1:]:
        parts = line.split()
        if len(parts) >= 3:
            x.append(float(parts[0]))
            y.append(float(parts[1]))
            z.append(float(parts[2]))
            
    print(f"Loaded {len(x)} points!")
    return x, y, z

if __name__ == "__main__":
    # 1. Read your generated point cloud
    x, y, z = read_ply_file("output.ply")
    
    print("Launching browser...")
    
    # 2. Build the interactive 3D Scatter Plot
    fig = go.Figure(data=[go.Scatter3d(
        x=x, y=y, z=z,
        mode='markers',
        marker=dict(
            size=3,
            color=z,               # This is a pro-tip: Color the points based on their Z (depth) value!
            colorscale='Viridis',  # Adds a cool heat-map color effect
            opacity=0.8
        )
    )])

    # 3. Clean up the layout and keep proportions mathematically accurate
    fig.update_layout(
        title="My 3D Reconstruction",
        margin=dict(l=0, r=0, b=0, t=40),
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Depth (Z)',
            aspectmode='data'      # CRITICAL: Ensures the statue isn't stretched or squished
        )
    )

    # 4. The magic command that instantly pops open Safari/Chrome
    fig.show()