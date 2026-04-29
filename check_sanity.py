import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

df = pd.read_csv('ocr_dataset/labels.csv')
print(f"Total crops: {len(df)}")
print(f"Label length distribution:\n{df['label'].str.len().value_counts().sort_index()}")

# Show 8 random crops with their labels
sample = df.sample(min(8, len(df)), random_state=1).reset_index(drop=True)
fig, axes = plt.subplots(2, 4, figsize=(16, 5))
for i, ax in enumerate(axes.flat):
    if i >= len(sample):
        ax.axis('off')
        continue
    img_path = os.path.join('ocr_dataset', sample.loc[i, 'filename'])
    img = mpimg.imread(img_path)
    ax.imshow(img, cmap='gray')
    ax.set_title(sample.loc[i, 'label'], fontsize=12, fontweight='bold')
    ax.axis('off')
plt.tight_layout()
plt.show()