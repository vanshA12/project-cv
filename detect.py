from ultralytics import YOLO
import cv2
import os

model = YOLO("yolov8n.pt")

# Image path
image_path = r"c:\Users\Dell\OneDrive\Pictures\Screenshots\Screenshot 2026-04-26 214242.png"

# Run detection
results = model(image_path)

# Allowed classes (Surveillance focus)
allowed_classes = ["person", "cell phone", "backpack", "handbag", "suitcase","scissors"]

# Create output folder
os.makedirs("outputs", exist_ok=True)

# Process results
for r in results:
    img = r.orig_img.copy()

    detected_labels = set()

    for box in r.boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]

        # Filter only required classes
        if label in allowed_classes:
            detected_labels.add(label)

            # Get box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Draw rectangle
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Put label text
            cv2.putText(img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Show result in new window
    cv2.imshow("Filtered Detection", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # Save output image
    cv2.imwrite("outputs/result.jpg", img)

    # Print detected objects
    print("\nFiltered Detected Objects:\n")
    if detected_labels:
        for label in detected_labels:
            print(label)
    else:
        print("No relevant objects detected")




