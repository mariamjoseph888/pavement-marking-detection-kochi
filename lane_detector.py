import cv2
import numpy as np
import os
import json
from datetime import datetime

print("🚗 Pavement Marking Detector for Kochi Roads")
print("=" * 50)

def read_image(image_path):
    """PHASE 1.1: Load image from file"""
    print(f"📸 Loading: {image_path}")
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"❌ Image not found: {image_path}")
    
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"❌ Failed to load: {image_path}")
    
    print(f"   ✅ Loaded {img.shape[1]}x{img.shape[0]} image")
    return img

def preprocess_image(img):
    """PHASE 1.2-1.4: Resize + Grayscale + Blur"""
    print("🔧 Preprocessing...")
    
    # Resize to standard size (keeps aspect ratio)
    height, width = img.shape[:2]
    if max(height, width) > 1000:
        scale = 1000 / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)
        img = cv2.resize(img, (new_width, new_height))
        print(f"   📐 Resized to {new_width}x{new_height}")
    
    # Convert BGR to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Gaussian blur to reduce noise
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    
    print("   ✅ Preprocessing complete")
    return img, blur

def detect_edges(blur):
    """PHASE 2: Canny Edge Detection (our 'AI model')"""
    print("🧠 Detecting edges...")
    edges = cv2.Canny(blur, 50, 150)
    print("   ✅ Edges detected")
    return edges

def mask_road_area(edges, img_shape):
    """PHASE 3.1: Region of Interest (focus on road)"""
    print("🎯 Masking road area...")
    height, width = img_shape[:2]
    
    # Trapezoid mask focusing bottom 70% (where roads usually are)
    trapezoid = np.array([
        [0, height],
        [width//2 - 50, int(height*0.65)], 
        [width//2 + 50, int(height*0.65)],
        [width, height]
    ], np.int32)
    
    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, [trapezoid], 255)
    masked_edges = cv2.bitwise_and(edges, mask)
    
    print("   ✅ Road area masked")
    return masked_edges

def find_pavement_lines(masked_edges):
    """PHASE 3.2: Hough Transform (find straight lines)"""
    print("📏 Finding pavement markings...")
    
    # HoughLinesP parameters (tuned for aerial images)
    lines = cv2.HoughLinesP(
        masked_edges,          # Input edge image
        rho=2,                 # Distance resolution
        theta=np.pi/180,       # Angle resolution
        threshold=30,          # Minimum votes
        minLineLength=30,      # Minimum line length
        maxLineGap=15          # Maximum gap between segments
    )
    
    print(f"   ✅ Found {len(lines) if lines is not None else 0} line segments")
    return lines

def draw_detected_lines(img, lines):
    """PHASE 4: Visualize results"""
    print("🎨 Drawing results...")
    
    # Create blank image for lines
    line_img = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.uint8)
    
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            # Draw thick yellow lines for pavement markings
            cv2.line(line_img, (x1, y1), (x2, y2), (0, 255, 255), 4)
    
    # Overlay lines on original image
    result = cv2.addWeighted(img, 0.8, line_img, 1, 0)
    
    print("   ✅ Visualization complete")
    return result

def export_geojson(lines, img_shape, output_prefix, image_corners):
    """PHASE 5: Convert to GIS vector format"""
    print("🗺️  Exporting to GeoJSON...")
    
    height, width = img_shape[:2]
    
    features = []
    if lines is not None:
        for i, line in enumerate(lines):
            x1, y1, x2, y2 = line[0]
            
            # Simple pixel-to-latlon (you'll replace with real coords)
            lon1 = image_corners['tl_lon'] + (x1/width) * (image_corners['br_lon'] - image_corners['tl_lon'])
            lat1 = image_corners['tl_lat'] + (y1/height) * (image_corners['br_lat'] - image_corners['tl_lat'])
            lon2 = image_corners['tl_lon'] + (x2/width) * (image_corners['br_lon'] - image_corners['tl_lon'])
            lat2 = image_corners['tl_lat'] + (y2/height) * (image_corners['br_lat'] - image_corners['tl_lat'])
            
            feature = {
                "type": "Feature",
                "properties": {
                    "id": i,
                    "type": "LINE",
                    "length_pixels": int(np.sqrt((x2-x1)**2 + (y2-y1)**2))
                },
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[lon1, lat1], [lon2, lat2]]
                }
            }
            features.append(feature)
    
    geojson = {
        "type": "FeatureCollection",
        "metadata": {
            "generated": datetime.now().isoformat(),
            "source": output_prefix
        },
        "features": features
    }
    
    filename = f"{output_prefix}_markings.geojson"
    with open(filename, 'w') as f:
        json.dump(geojson, f, indent=2)
    
    print(f"   ✅ Saved {len(features)} markings to {filename}")
    return filename

def process_single_image(image_path, output_prefix, image_corners):
    """Complete 6-phase pipeline for one image"""
    print(f"\n{'='*60}")
    print(f"🚀 PROCESSING: {output_prefix.upper()}")
    print(f"{'='*60}")
    
    # PHASE 1: Load and prepare
    img = read_image(image_path)
    img_processed, blur = preprocess_image(img)
    
    # PHASE 2: Edge detection
    edges = detect_edges(blur)
    
    # PHASE 3: Mask + Hough lines
    masked_edges = mask_road_area(edges, img_processed.shape)
    lines = find_pavement_lines(masked_edges)
    
    # PHASE 4: Draw results
    result_img = draw_detected_lines(img_processed, lines)
    
    # Save intermediate results
    cv2.imwrite(f"{output_prefix}_original.png", img)
    cv2.imwrite(f"{output_prefix}_processed.png", img_processed)
    cv2.imwrite(f"{output_prefix}_edges.png", edges)
    cv2.imwrite(f"{output_prefix}_masked.png", masked_edges)
    cv2.imwrite(f"{output_prefix}_result.png", result_img)
    
    # PHASE 5: Export GeoJSON
    geojson_file = export_geojson(lines, img_processed.shape, output_prefix, image_corners)
    
    print(f"\n✅ COMPLETE! Check these files:")
    print(f"   📊 {output_prefix}_result.png (visual result)")
    print(f"   🗺️  {geojson_file} (GIS vectors)")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    # Define your image coordinates (get these from Google Maps!)
    INFOPARK_COORDS = {
        'tl_lat': 10.0150, 'tl_lon': 76.3570,  # Top-left corner
        'br_lat': 10.0100, 'br_lon': 76.3630   # Bottom-right corner
    }
    
    VYTTILA_COORDS = {
        'tl_lat': 9.9950, 'tl_lon': 76.3050,
        'br_lat': 9.9900, 'br_lon': 76.3100
    }
    
    # Process both images
    process_single_image("infopark_expressway.png", "infopark", INFOPARK_COORDS)
    process_single_image("vytilla flyover.png", "vytilla", VYTTILA_COORDS)
    
    print("\n ALL DONE! Check your results and open GeoJSON in QGIS!")

