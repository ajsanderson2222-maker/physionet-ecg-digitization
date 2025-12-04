#!/usr/bin/env python3
"""
Check if paper speed metadata is consistent across ECG images
"""

import cv2
import numpy as np
import pytesseract
from pathlib import Path
import random

# Sample random records
train_dir = Path("data/train")
all_records = [d.name for d in train_dir.iterdir() if d.is_dir()]

# Take a random sample
random.seed(42)
sample_records = random.sample(all_records, min(20, len(all_records)))

print("="*80)
print("CHECKING PAPER SPEED METADATA")
print("="*80)

results = []

for record in sample_records:
    img_path = train_dir / record / f"{record}-0001.png"

    if not img_path.exists():
        continue

    try:
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]

        # Extract footer region (bottom 10% of image)
        footer = img[int(h*0.90):, :]

        # Convert to grayscale for OCR
        footer_gray = cv2.cvtColor(footer, cv2.COLOR_BGR2GRAY)

        # Use OCR to read text
        text = pytesseract.image_to_string(footer_gray, config='--psm 6')

        # Look for paper speed indicators
        paper_speed = None
        voltage_gain = None

        if 'mm/s' in text.lower():
            # Extract number before mm/s
            import re
            match = re.search(r'(\d+)\s*mm/s', text, re.IGNORECASE)
            if match:
                paper_speed = match.group(1)

        if 'mm/mv' in text.lower():
            # Extract number before mm/mV
            import re
            match = re.search(r'(\d+)\s*mm/mv', text, re.IGNORECASE)
            if match:
                voltage_gain = match.group(1)

        results.append({
            'record': record[:12],
            'paper_speed': paper_speed,
            'voltage_gain': voltage_gain,
            'footer_text': text.strip()[:50]  # First 50 chars
        })

        print(f"{record[:12]:15s} | Paper: {paper_speed or 'N/A':>5s} mm/s | Gain: {voltage_gain or 'N/A':>5s} mm/mV")

    except Exception as e:
        print(f"{record[:12]:15s} | Error: {e}")

print("\n" + "="*80)
print("SUMMARY")
print("="*80)

# Count unique paper speeds
paper_speeds = [r['paper_speed'] for r in results if r['paper_speed']]
voltage_gains = [r['voltage_gain'] for r in results if r['voltage_gain']]

if paper_speeds:
    from collections import Counter
    speed_counts = Counter(paper_speeds)
    print(f"\nPaper Speed Distribution:")
    for speed, count in speed_counts.most_common():
        print(f"  {speed} mm/s: {count} images")
else:
    print("\nNo paper speed detected (OCR may need adjustment)")

if voltage_gains:
    from collections import Counter
    gain_counts = Counter(voltage_gains)
    print(f"\nVoltage Gain Distribution:")
    for gain, count in gain_counts.most_common():
        print(f"  {gain} mm/mV: {count} images")

print("\n" + "="*80)
