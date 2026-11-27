import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, List

# 1. Feature Extraction

def extract_sift_features(image_folder: str) -> Tuple[List[np.ndarray], List[List[cv2.KeyPoint]], List[np.ndarray]]:
    """
    Grabs all standard images from a folder and finds SIFT keypoints.
    """
    folder = Path(image_folder)
    
    # Pathlib makes grabbing specific file types much cleaner than os/glob
    extensions = {'.jpg', '.jpeg', '.png'}
    image_paths = [p for p in folder.iterdir() if p.suffix.lower() in extensions]
    image_paths.sort()
    
    images, all_keypoints, all_descriptors = [], [], []
    
    # We lower the contrast threshold slightly. The default is 0.04, 
    # but dropping it to 0.03 helps pick up features in shadows or on smooth surfaces.
    sift = cv2.SIFT_create(contrastThreshold=0.03)
    
    print(f"Found {len(image_paths)} images. Hunting for features...")

    for path in image_paths:
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        
        if img is None: 
            print(f"Warning: OpenCV couldn't read {path.name}. Skipping.")
            continue
            
        keypoints, descriptors = sift.detectAndCompute(img, None)
        
        images.append(img)
        all_keypoints.append(keypoints)
        all_descriptors.append(descriptors)
        
        print(f" -> Found {len(keypoints)} points in {path.name}")
        
    return images, all_keypoints, all_descriptors

# 2. Feature Matching & Cleanup

def match_and_filter_features(kpts1: List[cv2.KeyPoint], kpts2: List[cv2.KeyPoint], 
                              desc1: np.ndarray, desc2: np.ndarray) -> List[cv2.DMatch]:
    """
    Matches features between two images and aggressively filters out the bad guesses.
    """
    # 1. Setup FLANN (Fast Library for Approximate Nearest Neighbors)
    # trees=5 is the standard recommendation for SIFT
    index_params = dict(algorithm=1, trees=5) # FLANN_INDEX_KDTREE = 1
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    
    # Find the top 2 matches for every point so we can compare them
    raw_matches = flann.knnMatch(desc1, desc2, k=2)
    
    # 2. Lowe's Ratio Test
    # If the best match isn't significantly better than the second-best match, 
    # it's probably a repetitive pattern (like a brick wall) or noise. Throw it out.
    good_matches = []
    for best_match, second_best in raw_matches:
        if best_match.distance < 0.7 * second_best.distance:
            good_matches.append(best_match)
            
    print(f"Matches surviving Lowe's Ratio Test: {len(good_matches)}")
            
    if len(good_matches) < 8:
        print("Error: Need at least 8 matches to do 3D math.")
        return []

    # 3. RANSAC Geometric Verification
    # Extract the actual (x, y) pixel coordinates of our matched points
    pts1 = np.float32([kpts1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kpts2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # Calculate the Fundamental Matrix. 
    # This checks if the points follow the physical rules of moving cameras.
    # The 'mask' will flag outliers (1 for good, 0 for garbage).
    _, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 3.0, 0.99)

    verified_matches = []
    if mask is not None:
        mask_list = mask.ravel().tolist()
        for i, match in enumerate(good_matches):
            if mask_list[i] == 1:
                verified_matches.append(match)
                
    print(f"Matches after RANSAC (Strict Geometry Check): {len(verified_matches)}")
    return verified_matches


# 3. 3D Math & Triangulation

def reconstruct_3d(kpts1: List[cv2.KeyPoint], kpts2: List[cv2.KeyPoint], 
                   matches: List[cv2.DMatch], image_shape: Tuple[int, int], 
                   filename: str = "output.ply"):
    """
    Figures out how the camera moved between the two shots, then triangulates
    the 2D pixels into a 3D point cloud.
    """
    print("\nStarting 3D Triangulation...")
    
    # Grab the final, verified (x,y) pixel coordinates
    pts1 = np.float32([kpts1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kpts2[m.trainIdx].pt for m in matches])
    
    # Step 1: Fake the Camera Matrix (K)
    # We don't have a pre-calibrated camera, so we have to guess the focal length.
    # 0.8 * max(width, height) is a standard rule-of-thumb for modern phone cameras.
    h, w = image_shape[:2]
    focal_length = max(w, h) * 0.8 
    center_x, center_y = w / 2, h / 2
    
    K = np.array([
        [focal_length, 0, center_x],
        [0, focal_length, center_y],
        [0, 0, 1]
    ], dtype=np.float64)
    
    # Step 2: Essential Matrix & Camera Pose
    # The Essential Matrix relates the two cameras in actual 3D space (unlike Fundamental which is just pixels)
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    
    # Extract Rotation (R) and Translation (t) to figure out exactly how the camera moved
    _, R, t, pose_mask = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
    
    # Only keep points that make sense being in front of both cameras
    valid_pts1 = pts1[pose_mask.ravel() > 0]
    valid_pts2 = pts2[pose_mask.ravel() > 0]
    
    print(f"Points ready for actual 3D triangulation: {len(valid_pts1)}")
    
    # Step 3: Set up the Projection Matrices
    # We assume the first photo was taken at the origin (0,0,0) with no rotation.
    P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
    
    # The second photo was taken from our recovered Rotation and Translation.
    P2 = K @ np.hstack((R, t))
    
    # Step 4: Triangulate!
    # Shoot rays from both cameras through the 2D pixels and find where they intersect in 3D.
    points4D = cv2.triangulatePoints(P1, P2, valid_pts1.T, valid_pts2.T)
    
    # Convert from homogeneous math coordinates (x,y,z,w) to normal 3D coordinates (x,y,z)
    points3D = points4D[:3, :] / points4D[3, :]
    points3D = points3D.T 
    
    # Export for viewing
    save_ply(filename, points3D)

def save_ply(filename: str, points: np.ndarray):
    """Writes an array of 3D points to a standard .ply file."""
    with open(filename, 'w') as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\nend_header\n")
        
        # Format the floats neatly so the file is easy to read
        for p in points:
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}\n")
            
    print(f"Successfully saved {len(points)} points to {filename}!")


# Main Execution
if __name__ == "__main__":
    FOLDER_PATH = "images" 
    
    imgs, kpts, descs = extract_sift_features(FOLDER_PATH)
    
    if len(imgs) >= 2:
        print("\nMatching Image 1 and Image 2...")
        
        matches = match_and_filter_features(kpts[0], kpts[1], descs[0], descs[1])
        
        # Need a solid handful of points to get a meaningful point cloud
        if len(matches) > 20: 
            reconstruct_3d(kpts[0], kpts[1], matches, imgs[0].shape)
        else:
            print("Error: Not enough high-quality matches to generate 3D.")
    else:
        print("Error: Need at least 2 images in the folder to do stereo vision.")