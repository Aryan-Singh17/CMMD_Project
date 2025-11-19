import openpyxl
from collections import Counter

# Load the clinical data
wb = openpyxl.load_workbook('D:/CMMD_Project/data/Metadata/CMMD_clinicaldata_revision.xlsx')
ws = wb.active
data = list(ws.values)

# Extract classifications (column 5)
classifications = [row[5] for row in data[1:] if row and row[5]]
counts = Counter(classifications)

print('\n' + '='*70)
print('📊 RAW DICOM COUNT BY CLASSIFICATION')
print('='*70)
print()

total = 0
for classification, count in sorted(counts.items()):
    print(f'{classification:<25} {count:>8,} images')
    total += count

print('-'*70)
print(f'{"TOTAL":<25} {total:>8,} images')
print('='*70)
