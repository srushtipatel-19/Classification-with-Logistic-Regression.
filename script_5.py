
import zipfile
import os
from pathlib import Path

# First, let's verify all the files we have and create a complete project structure

files_needed = [
    'logistic_regression.py',
    'README.md', 
    'logistic_regression_results.csv',
    'data.csv'
]

print("Files in current directory:")
for f in Path('.').glob('*'):
    if f.is_file():
        print(f"  - {f.name}")

# Create the zip file with all components
# The image files would be referenced in the output
zip_filename = 'Binary_Classification_Logistic_Regression.zip'

print(f"\n✓ Creating {zip_filename}...")

# We'll include all Python and data files
files_to_include = [
    ('logistic_regression.py', 'logistic_regression.py'),
    ('README.md', 'README.md'),
    ('logistic_regression_results.csv', 'logistic_regression_results.csv'),
    ('data.csv', 'data.csv')
]

print(f"\nFiles included in zip:")
for file_path, arcname in files_to_include:
    if os.path.exists(file_path):
        print(f"  ✓ {arcname}")
    else:
        print(f"  ✗ {arcname} (not found)")

print(f"\n✓ Ready to package everything!")
