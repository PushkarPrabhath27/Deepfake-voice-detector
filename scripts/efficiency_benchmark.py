import torch
import torch.nn as nn
from transformers import AutoModel
import time
import numpy as np
import json
import os

class AttentionPooling(nn.Module):
    def __init__(self, d_model=768):
        super().__init__()
        self.attention = nn.Linear(d_model, 1)

    def forward(self, hidden_states):
        scores = self.attention(hidden_states)
        weights = torch.softmax(scores, dim=1)
        return (hidden_states * weights).sum(dim=1)

class W2VDeepfakeDetectorV2(nn.Module):
    def __init__(self, model_name="facebook/wav2vec2-base", mlp_layers=3, freeze=True):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, output_hidden_states=True)
        if freeze:
            for param in self.encoder.parameters():
                param.requires_grad = False
        self.layer_weights = nn.Parameter(torch.ones(12) / 12)
        self.attn_pool = AttentionPooling(768)
        self.classifier = nn.Sequential(
            nn.Linear(768, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 64),  nn.GELU(), nn.Dropout(0.1),
            nn.Linear(64, 1)
        )

    def forward(self, input_values, return_latents=False):
        outputs = self.encoder(input_values)
        hidden_states = torch.stack(outputs.hidden_states[1:13], dim=1)
        weights = torch.softmax(self.layer_weights, dim=0)
        weighted = (hidden_states * weights.view(1, 12, 1, 1)).sum(dim=1)
        pooled = self.attn_pool(weighted)
        logits = self.classifier(pooled).squeeze(-1)
        if return_latents: return logits, pooled
        return logits

def main():
    print("Loading model for efficiency benchmarking...")
    model = W2VDeepfakeDetectorV2()
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.classifier.parameters()) + sum(p.numel() for p in model.attn_pool.parameters()) + model.layer_weights.numel()
    frozen_params = total_params - trainable_params
    
    print(f"Total:     {total_params/1e6:.2f}M parameters")
    print(f"Frozen:    {frozen_params/1e6:.2f}M (encoder)")
    print(f"Trainable: {trainable_params/1e3:.0f}K (classifier)")
    ratio = frozen_params / trainable_params
    print(f"Ratio:     {ratio:.0f}x more frozen than trainable")

    try:
        from thop import profile
        input_sample = torch.randn(1, 64000)
        flops, _ = profile(model, inputs=(input_sample,), verbose=False)
        print(f"FLOPs per inference: {flops/1e9:.2f} GFLOPs")
    except ImportError:
        print("Please install thop 'pip install thop' to compute FLOPs.")
        flops = 0

    print("Measuring CPU latency...")
    model_cpu = model.cpu().eval()
    input_cpu = torch.randn(1, 64000)

    for _ in range(10):
        with torch.no_grad():
            _ = model_cpu(input_cpu)

    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model_cpu(input_cpu)
        times.append((time.perf_counter() - t0) * 1000)

    p50 = np.percentile(times, 50)
    p95 = np.percentile(times, 95)
    p99 = np.percentile(times, 99)
    rtf = 4000 / p50
    
    print(f"CPU latency p50: {p50:.1f}ms")
    print(f"CPU latency p95: {p95:.1f}ms")
    print(f"CPU latency p99: {p99:.1f}ms")
    print(f"Real-time factor: {rtf:.1f}x (processes {rtf:.1f}s of audio per second)")

    os.makedirs("Results/phase14outputs", exist_ok=True)
    with open("Results/phase14outputs/efficiency_metrics.json", "w") as f:
        json.dump({
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
            "flops_g": float(flops/1e9),
            "cpu_latency_p50_ms": float(p50),
            "cpu_latency_p95_ms": float(p95),
            "cpu_latency_p99_ms": float(p99),
            "real_time_factor": float(rtf)
        }, f, indent=4)

if __name__ == "__main__":
    main()
