import pandas as pd
import os

def main():
    data = [
        {"System": "LFCC-GMM (official 2019)", "EER (%)": "8.09", "minDCF": "0.2116", "Params Trained": "classical", "Year": "2019", "Source": "[1]"},
        {"System": "CQCC-GMM (official 2019)", "EER (%)": "9.57", "minDCF": "0.2366", "Params Trained": "classical", "Year": "2019", "Source": "[1]"},
        {"System": "RawNet2", "EER (%)": "5.31", "minDCF": "0.1213", "Params Trained": "~25M", "Year": "2021", "Source": "[2]"},
        {"System": "AASIST", "EER (%)": "0.83", "minDCF": "0.0275", "Params Trained": "~297K", "Year": "2022", "Source": "[3]"},
        {"System": "Wav2Vec2 (Fine-Tuned) [4]", "EER (%)": "1.89", "minDCF": "0.0520", "Params Trained": "~95M", "Year": "2022", "Source": "[4]"},
        {"System": "Ours (Frozen Wav2Vec2 V2)", "EER (%)": "1.42", "minDCF": "0.0054", "Params Trained": "250K", "Year": "2025", "Source": "Ours"}
    ]

    df = pd.DataFrame(data)
    
    os.makedirs("Results/phase14outputs", exist_ok=True)
    csv_path = "Results/phase14outputs/comparison_table.csv"
    tex_path = "Results/phase14outputs/comparison_table.tex"
    
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")

    # Generate LaTeX table
    latex_str = "\\begin{table}[htbp]\n"
    latex_str += "\\centering\n"
    latex_str += "\\caption{Comparison with State-of-the-Art on ASVspoof 2019 LA Evaluation Set}\n"
    latex_str += "\\label{tab:sota}\n"
    latex_str += "\\resizebox{\\columnwidth}{!}{\n"
    latex_str += "\\begin{tabular}{l c c c c c}\n"
    latex_str += "\\toprule\n"
    latex_str += "\\textbf{System} & \\textbf{EER (\\%)} & \\textbf{minDCF} & \\textbf{Params Trained} & \\textbf{Year} & \\textbf{Source}\\\\\n"
    latex_str += "\\midrule\n"
    
    for _, row in df.iterrows():
        if "Ours" in row["System"]:
            latex_str += f"\\textbf{{{row['System']}}} & \\textbf{{{row['EER (%)']}}} & \\textbf{{{row['minDCF']}}} & \\textbf{{{row['Params Trained']}}} & \\textbf{{{row['Year']}}} & \\textbf{{{row['Source']}}}\\\\\n"
        else:
            latex_str += f"{row['System']} & {row['EER (%)']} & {row['minDCF']} & {row['Params Trained']} & {row['Year']} & {row['Source']}\\\\\n"
    
    latex_str += "\\bottomrule\n"
    latex_str += "\\end{tabular}\n"
    latex_str += "}\n"
    latex_str += "\\end{table}\n"

    with open(tex_path, "w") as f:
        f.write(latex_str)
        
    print(f"Saved {tex_path}")

if __name__ == "__main__":
    main()
