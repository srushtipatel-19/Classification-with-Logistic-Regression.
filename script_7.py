
import zipfile
import os
from pathlib import Path

# Create the zip file with all project files
zip_filename = 'Binary_Classification_Logistic_Regression.zip'

files_to_include = [
    'logistic_regression.py',
    'README.txt',
    'logistic_regression_results.csv',
    'data.csv',
    'confusion_matrix.png',
    'roc_curve.png',
    'threshold_tuning.png',
    'chart.png'  # This contains sigmoid function
]

print(f"Creating {zip_filename}...")
print("=" * 60)

with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
    for file in files_to_include:
        if os.path.exists(file):
            arcname = f'Binary_Classification_Logistic_Regression/{file}'
            zipf.write(file, arcname)
            print(f"✓ Added: {file}")
        else:
            print(f"✗ Skipped (not found): {file}")

print("=" * 60)
print(f"\n✓ {zip_filename} created successfully!")

# Get zip file size
zip_size = os.path.getsize(zip_filename)
print(f"✓ File size: {zip_size / (1024*1024):.2f} MB")

# List contents of zip
print(f"\nZip file contents:")
with zipfile.ZipFile(zip_filename, 'r') as zipf:
    for info in zipf.filelist:
        print(f"  - {info.filename} ({info.file_size} bytes)")

print("\n" + "=" * 60)
print("PROJECT READY TO UPLOAD!")
print("=" * 60)
print(f"\nFile: {zip_filename}")
print("\nContains:")
print("  ✓ logistic_regression.py - Main Python script")
print("  ✓ README.txt - Complete documentation")
print("  ✓ logistic_regression_results.csv - Results summary")
print("  ✓ data.csv - Breast Cancer dataset")
print("  ✓ confusion_matrix.png - Confusion matrix visualization")
print("  ✓ roc_curve.png - ROC curve visualization")
print("  ✓ threshold_tuning.png - Threshold analysis")
print("  ✓ chart.png - Sigmoid function visualization")
print("\nReady to extract and use!")
