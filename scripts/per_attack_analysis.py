import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, roc_auc_score
import sys
import os

def compute_eer(scores, labels):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    eer = fpr[np.nanargmin(np.absolute((fnr - fpr)))] * 100
    return eer

def compute_min_dcf(scores, labels, p_target=0.05, c_miss=1, c_fa=1):
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    return dcf.min()

def main():
    proto_path = "Results/phase14outputs/LA.CM.eval.trl.txt"
    scores_path = "Results/phase14outputs/official_scores.txt"

    if not os.path.exists(proto_path) or not os.path.exists(scores_path):
        print("Waiting for official_scoring.py to finish creating scores.")
        return

    # Read protocol file: SPEAKER_ID UTT_ID - SYSTEM_ID LABEL
    protocol = pd.read_csv(proto_path, sep=' ', header=None, names=["speaker_id", "utt_id", "dash", "system_id", "label"])
    
    # Read scores file: UTT_ID SCORE
    scores = pd.read_csv(scores_path, sep=' ', header=None, names=["utt_id", "score"])

    # Merge on utterance ID
    merged = pd.merge(protocol, scores, on="utt_id")
    merged["int_label"] = (merged["label"] == "spoof").astype(int) # 1 for spoof, 0 for bonafide
    merged["score"] = 1.0 - merged["score"] # revert back to spoof probability if score was bonafide

    bonafide_mask = merged["int_label"] == 0
    bonafide_scores = merged.loc[bonafide_mask, "score"].values
    bonafide_labels = merged.loc[bonafide_mask, "int_label"].values

    attack_types = sorted(merged.loc[~bonafide_mask, "system_id"].unique())

    vocoders = {
        "A07": "Vocoder (WaveNet)",
        "A08": "Vocoder (Neural Source Filter)",
        "A09": "Vocoder (WaveRNN)",
        "A10": "Vocoder (WaveRNN)",
        "A11": "Vocoder (Griffin-Lim)",
        "A12": "Vocoder (Neural Source Filter)",
        "A13": "Vocoder (Waveform)",
        "A14": "Vocoder (Waveform)",
        "A15": "Vocoder (Waveform)",
        "A16": "Vocoder (Wavefile)",
        "A17": "Vocoder (Wavefile)",
        "A18": "Vocoder (Wavefile)",
        "A19": "Vocoder (Traditional)"
    } # Approximate mapping based on ASVspoof 2019 paper

    results = {}
    table_rows = []

    print(f"{'Attack':<8} | {'N Samples':<10} | {'EER (%)':<8} | {'minDCF':<8} | {'AUC':<8} | {'Vocoder Type'}")
    print("-" * 75)

    hardest_attack = ""
    hardest_eer = 0.0
    easiest_attack = ""
    easiest_eer = 100.0

    for attack in attack_types:
        mask = merged["system_id"] == attack
        attack_scores = merged.loc[mask, "score"].values
        attack_labels = merged.loc[mask, "int_label"].values

        comb_scores = np.concatenate([bonafide_scores, attack_scores])
        comb_labels = np.concatenate([bonafide_labels, attack_labels])

        if len(np.unique(comb_labels)) < 2:
            continue

        a_auc = roc_auc_score(comb_labels, comb_scores)
        a_eer = compute_eer(comb_scores, comb_labels)
        a_dcf = compute_min_dcf(comb_scores, comb_labels, p_target=0.05)

        if a_eer > hardest_eer:
            hardest_eer = a_eer
            hardest_attack = attack
        if a_eer < easiest_eer:
            easiest_eer = a_eer
            easiest_attack = attack

        n_samples = len(attack_scores)
        vocoder = vocoders.get(attack, "Unknown")

        results[attack] = {"eer": float(a_eer), "mindcf": float(a_dcf), "auc": float(a_auc), "n_samples": n_samples}
        
        row = f"{attack:<8} | {n_samples:<10} | {a_eer:<8.2f} | {a_dcf:<8.4f} | {a_auc:<8.4f} | {vocoder}"
        table_rows.append([attack, n_samples, f"{a_eer:.2f}", f"{a_dcf:.4f}", f"{a_auc:.4f}", vocoder])
        print(row)

    os.makedirs("Results/phase14outputs", exist_ok=True)
    with open("Results/phase14outputs/per_attack_breakdown.json", "w") as f:
        json.dump(results, f, indent=4)

    df = pd.DataFrame(table_rows, columns=["Attack", "N Samples", "EER (%)", "minDCF", "AUC", "Vocoder Type"])
    df.to_csv("Results/phase14outputs/per_attack_table.csv", index=False)

    print("-" * 75)
    print(f"Easiest attack: {easiest_attack} with EER {easiest_eer:.2f}%")
    print(f"Hardest attack: {hardest_attack} with EER {hardest_eer:.2f}%")

if __name__ == "__main__":
    main()
