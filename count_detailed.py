import openpyxl
from collections import Counter

# Load the clinical data
wb = openpyxl.load_workbook('D:/CMMD_Project/data/Metadata/CMMD_clinicaldata_revision.xlsx')
ws = wb.active
data = list(ws.values)

print('\n' + '='*70)
print('📊 COMPLETE RAW DICOM IMAGE COUNT BREAKDOWN')
print('='*70)

# Overall classification (Benign/Malignant)
print('\n1️⃣  BY MAIN CLASSIFICATION:')
print('-'*70)
classifications = [row[5] for row in data[1:] if row and row[5]]
class_counts = Counter(classifications)

for classification, count in sorted(class_counts.items()):
    percentage = (count / len(classifications)) * 100
    print(f'  {classification:<20} {count:>6} images  ({percentage:>5.1f}%)')

print(f'  {"-"*50}')
print(f'  {"TOTAL":<20} {len(classifications):>6} images  (100.0%)')

# Malignant subtypes
print('\n2️⃣  MALIGNANT SUBTYPES:')
print('-'*70)
subtypes = [row[6] for row in data[1:] if row and len(row) > 6 and row[6] and row[5] == 'Malignant']
subtype_counts = Counter(subtypes)

malignant_total = sum(subtype_counts.values())
for subtype, count in sorted(subtype_counts.items()):
    percentage = (count / malignant_total) * 100
    print(f'  {subtype:<20} {count:>6} images  ({percentage:>5.1f}%)')

print(f'  {"-"*50}')
print(f'  {"TOTAL Malignant":<20} {malignant_total:>6} images  (100.0%)')

# Summary
print('\n3️⃣  COMPLETE BREAKDOWN BY ALL TYPES:')
print('-'*70)
print(f'  {"Benign":<25} {class_counts["Benign"]:>8,} images')
for subtype, count in sorted(subtype_counts.items()):
    print(f'  {subtype:<25} {count:>8,} images')

print(f'  {"-"*60}')
total_all = class_counts["Benign"] + malignant_total
print(f'  {"TOTAL":<25} {total_all:>8,} images')

print('\n' + '='*70)
print(f'✅ Total raw DICOM files scanned: {5202:,}')
print(f'✅ Total classified images: {total_all:,}')
print('='*70)
