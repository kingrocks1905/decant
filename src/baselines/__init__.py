"""
Baselines: mitigation methods from other papers, re-implemented inside our pipeline so they run on the
same data, model, LoRA and evaluation as SeleKT (only the training method differs).

  liminal.py   Liminal training (Yanagisawa, Gho et al., Findings of EMNLP 2026): KL(base || student)
               penalty with an annealed schedule. Used via finetune.py --kl-schedule liminal.
"""
