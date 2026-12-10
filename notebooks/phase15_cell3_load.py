def find_path(*patterns):
    for p in patterns:
        matches = glob.glob(p, recursive=True)
        if matches: return matches[0]
    return None

base       = find_path('/kaggle/input/asvspoof-2019-dataset/LA/LA',
                       '/kaggle/input/asvspoof2019/LA/LA',
                       '/kaggle/input/**/LA/LA')
test_prot  = find_path(
    f'{base}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt' if base else '',
    '/kaggle/input/**/ASVspoof2019.LA.cm.eval.trl.txt')
train_prot = find_path(
    f'{base}/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt' if base else '',
    '/kaggle/input/**/ASVspoof2019.LA.cm.train.trn.txt')
test_flac  = find_path(f'{base}/ASVspoof2019_LA_eval/flac' if base else '',
                       '/kaggle/input/**/ASVspoof2019_LA_eval/flac')
train_flac = find_path(f'{base}/ASVspoof2019_LA_train/flac' if base else '',
                       '/kaggle/input/**/ASVspoof2019_LA_train/flac')

print(f"Test  protocol:  {test_prot}")
print(f"Train protocol:  {train_prot}")
print(f"Test  flac dir:  {test_flac}")
print(f"Train flac dir:  {train_flac}")

def load_protocol(prot_path, flac_dir):
    items = []
    with open(prot_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5: continue
            utt_id = parts[1]
            attack = parts[3]
            label  = 0 if parts[4] == 'bonafide' else 1
            path   = os.path.join(flac_dir, f"{utt_id}.flac")
            if os.path.exists(path):
                items.append({'utt_id': utt_id, 'audio_path': path,
                              'label': label, 'attack_type': attack})
    return items

assert test_prot and test_flac, "Cannot find test protocol or flac dir!"
test_items = load_protocol(test_prot, test_flac)
print(f"Test items: {len(test_items)}")

class WavDataset(Dataset):
    def __init__(self, items, fe, is_train=False):
        self.items = items; self.fe = fe; self.train = is_train
    def _load(self, path):
        w, sr = torchaudio.load(path)
        if w.shape[0] > 1: w = w.mean(0, keepdim=True)
        w = w.squeeze(0)
        if sr != TARGET_SR: w = torchaudio.functional.resample(w, sr, TARGET_SR)
        n = len(w)
        if n >= CLIP_SAMPLES:
            s = torch.randint(0,n-CLIP_SAMPLES+1,(1,)).item() if self.train else (n-CLIP_SAMPLES)//2
            w = w[s:s+CLIP_SAMPLES]
        else:
            w = F.pad(w, (0, CLIP_SAMPLES-n))
        return w
    def __len__(self): return len(self.items)
    def __getitem__(self, idx):
        item = self.items[idx]
        w    = self._load(item['audio_path'])
        inp  = self.fe(w.numpy(), sampling_rate=TARGET_SR, return_tensors='pt', padding=False)
        return (inp.input_values.squeeze(0),
                torch.tensor(item['label'], dtype=torch.float32),
                item['utt_id'], item['attack_type'])

fe = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus")

model = WavLMDeepfakeDetectorV2()
if torch.cuda.device_count() > 1:
    model = nn.DataParallel(model)
model = model.to(device)
TRAINING_RAN = False
history_log  = []

if WAVLM_CHECKPOINT is not None:
    state = torch.load(WAVLM_CHECKPOINT, map_location=device)
    if any(k.startswith('module.') for k in state.keys()):
        state = {k[7:]: v for k, v in state.items()}
        print("Stripped DataParallel prefix.")
    try:
        core = model.module if hasattr(model, 'module') else model
        miss, unexp = core.load_state_dict(state, strict=False)
        print(f"Loaded. Missing: {len(miss)}  Unexpected: {len(unexp)}")
        if len(miss) > 10:
            print("Too many missing keys. Retraining.")
            WAVLM_CHECKPOINT = None
        else:
            model.eval()
            dummy = torch.randn(2, CLIP_SAMPLES).to(device)
            with torch.no_grad(): out = core(dummy)
            print(f"Forward pass OK: {out}")
            lw = torch.softmax(core.layer_weights, dim=0).detach().cpu().numpy()
            print(f"Layer weights: min={lw.min():.4f} max={lw.max():.4f}")
    except Exception as e:
        print(f"Load failed: {e}. Retraining.")
        WAVLM_CHECKPOINT = None

if WAVLM_CHECKPOINT is None:
    print("="*55)
    print("FALLBACK: Retraining WavLM Seed 42 (10 epochs)")
    print("="*55)
    TRAINING_RAN = True
    torch.manual_seed(42); np.random.seed(42)

    assert train_prot and train_flac, "Cannot find training data!"
    train_items = load_protocol(train_prot, train_flac)
    print(f"Train items: {len(train_items)}")
    assert len(train_items) > 0, "Training manifest is EMPTY."

    train_ds = WavDataset(train_items, fe, is_train=True)
    train_ld = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2)

    n_real = sum(1 for x in train_items if x['label'] == 0)
    n_fake = sum(1 for x in train_items if x['label'] == 1)
    pos_w  = torch.tensor([n_real / n_fake]).to(device)
    print(f"pos_weight={pos_w.item():.3f}  real={n_real}  fake={n_fake}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    core      = model.module if hasattr(model, 'module') else model
    optimizer = torch.optim.AdamW(
        list(core.classifier.parameters()) +
        list(core.attn_pool.parameters()) + [core.layer_weights],
        lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-5)

    best_loss = float('inf')
    for epoch in range(10):
        model.train()
        losses = []
        for x, y, _, __ in train_ld:
            x, y = x.to(device), y.to(device)
            loss = criterion(model(x), y)
            optimizer.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(core.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        avg_loss = float(np.mean(losses))
        history_log.append({'epoch': epoch + 1, 'loss': avg_loss})
        print(f"Epoch {epoch+1:2d} | Loss {avg_loss:.4f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(core.state_dict(), '/kaggle/working/wavlm_seed42_best.pt')

    core.load_state_dict(torch.load('/kaggle/working/wavlm_seed42_best.pt'))
    model.eval()
    print(f"Fallback done. Best loss: {best_loss:.4f}")
