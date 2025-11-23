import os
import glob

# Path to your dataset folder inside the project
DATASET_PATH = "dataset"
KEEP_COUNT = 400  # Number of images to keep per letter

for gesture in os.listdir(DATASET_PATH):
    gesture_folder = os.path.join(DATASET_PATH, gesture)

    if os.path.isdir(gesture_folder):
        print(f"Processing folder: {gesture}")

        # Get list of all image files in the folder
        images = glob.glob(os.path.join(gesture_folder, "*"))

        # Sort images alphabetically (even shuffled files become ordered)
        images.sort()

        # Images to delete (all after the first 400)
        images_to_delete = images[KEEP_COUNT:]

        # Delete extra images
        for img in images_to_delete:
            try:
                os.remove(img)
            except:
                pass

        print(f"✓ Kept {KEEP_COUNT} images | Deleted {len(images_to_delete)} images\n")

print("🎉 Dataset reduction complete!")
