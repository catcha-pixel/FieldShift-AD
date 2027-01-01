# Extra cells I used for the paper. Paste them into FieldShift_AD_v2.ipynb in Colab.
#
# Cell A: dataset statistics and the class distribution figure (about 5 minutes, no training).
#   Run notebook cells 1 to 6 first, then paste Cell A into a new cell below cell 6.
#
# Cell B: extra metrics (precision, F1, ROC-AUC) and confusion matrices.
#   Run the whole notebook first (about 45 minutes), then paste Cell B at the end.
#   GPU training is not exactly repeatable, so numbers can be a little different each run.

# ---------- Cell A: dataset statistics and figure ----------
import collections
raw = pd.DataFrame({'path': files})
raw['raw_label'] = raw.path.map(label_from_folder)
raw[['patient', 'scan', 'slice']] = pd.DataFrame(raw.path.map(parse).tolist(), index=raw.index)
n_dropped = int(raw[['raw_label', 'patient', 'slice']].isna().any(axis=1).sum())
raw = raw.dropna().reset_index(drop=True)
sizes = collections.Counter(Image.open(p).size for p in raw.path.sample(min(300, len(raw)), random_state=0))
acq = raw.groupby('patient').scan.nunique()
per_scan = raw.groupby('scan').size()
ORIG = ['NonDemented', 'VeryMild', 'Mild', 'Moderate']

print('Dataset statistics')
print('Total images found:', len(files), '| unparsable files dropped:', n_dropped)
print('Image sizes (width x height, sampled):', dict(sizes))
print('Images per original class:', raw.raw_label.value_counts().reindex(ORIG).to_dict())
print('Patients per original class:', raw.groupby('raw_label').patient.nunique().reindex(ORIG).to_dict())
print('Total patients:', raw.patient.nunique())
print('Acquisitions per patient: min', acq.min(), 'median', int(acq.median()), 'max', acq.max(),
      '| patients with >1 acquisition:', int((acq > 1).sum()))
print('Slices per acquisition: min', per_scan.min(), 'median', int(per_scan.median()), 'max', per_scan.max())
tab = pd.crosstab(pd.Series(SPLIT, name='split'), pd.Series([CLASSES[y] for y in Y], name='class')) // SLICES_PER_PATIENT
tab = tab.reindex(['train', 'val', 'test'])[CLASSES]
print('Patients per class per split:'); print(tab)
print('Samples used:', len(TRIP))

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
cnt = raw.groupby('raw_label').patient.nunique().reindex(ORIG)
ax[0].bar(['Non-Dem.', 'Very Mild', 'Mild', 'Moderate'], cnt.values, color=['#8EA9C9', '#1F3863', '#C55A11', '#7F6000'])
for i, v in enumerate(cnt.values): ax[0].text(i, v, str(v), ha='center', va='bottom', fontsize=8)
ax[0].set_ylim(0, cnt.max() * 1.18); ax[0].set_title('Patients per original class', fontsize=9); ax[0].set_ylabel('Patients', fontsize=8)
xs = np.arange(len(CLASSES)); w = 0.27
for k, (sp, col) in enumerate(zip(['train', 'val', 'test'], ['#1F3863', '#8EA9C9', '#C55A11'])):
    vals = tab.loc[sp].values
    ax[1].bar(xs + (k - 1) * w, vals, w, label=sp, color=col)
    for x, v in zip(xs + (k - 1) * w, vals): ax[1].text(x, v, str(v), ha='center', va='bottom', fontsize=7)
ax[1].set_ylim(0, tab.values.max() * 1.18); ax[1].set_xticks(xs); ax[1].set_xticklabels(['Non-Dem.', 'Very Mild', 'Mild+'])
ax[1].set_title('Patients per class after merging, by split', fontsize=9); ax[1].legend(fontsize=7)
for a in ax: a.tick_params(labelsize=8)
plt.tight_layout(); plt.savefig('class_distribution.png', dpi=300); plt.show()

# ---------- Cell B: extra metrics and confusion matrices ----------
from sklearn.metrics import accuracy_score, precision_score, f1_score, roc_auc_score, confusion_matrix
def patient_probs(m, S):
    d = pd.DataFrame(probs(m, S)); d['pat'] = Pte; d['y'] = Yte
    a = d.groupby('pat').mean()
    return a.y.astype(int).values, a[list(range(len(CLASSES)))].values
rng = np.random.default_rng(SEED)
S_worst = np.stack([fieldshift3(x, 0.25, 0.10, rng) for x in S_te])
print('model, condition, accuracy, balanced_acc, macro_precision, macro_recall, macro_F1, ROC_AUC(ovr)')
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4)); k = 0
for name, m in [('baseline', baseline), ('robust', robust)]:
    for cond, S in [('clean', S_te), ('worst', S_worst)]:
        yt, P = patient_probs(m, S); yp = P.argmax(1)
        print(name, cond, *[f'{v:.3f}' for v in [accuracy_score(yt, yp), balanced_accuracy_score(yt, yp),
              precision_score(yt, yp, average='macro', zero_division=0), recall_score(yt, yp, average='macro'),
              f1_score(yt, yp, average='macro'), roc_auc_score(yt, P, multi_class='ovr')]], sep=', ')
        cm = confusion_matrix(yt, yp, labels=range(3)); ax = axes[k]; k += 1
        ax.imshow(cm, cmap='Blues')
        for i in range(3):
            for j in range(3): ax.text(j, i, cm[i, j], ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
        ax.set_xticks(range(3)); ax.set_xticklabels(['ND', 'VM', 'M+']); ax.set_yticks(range(3)); ax.set_yticklabels(['ND', 'VM', 'M+'])
        ax.set_title(f'{name}, {cond}'); ax.set_xlabel('Predicted')
axes[0].set_ylabel('True (patients)')
plt.tight_layout(); plt.savefig('confusion_matrices.png', dpi=300); plt.show()
