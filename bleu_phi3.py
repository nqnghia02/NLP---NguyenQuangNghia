from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

# Đọc file
with open("data/test.vi", "r", encoding="utf-8") as ref_file:
    references = [line.strip().split() for line in ref_file.readlines()]

with open("data/pred_vi_refined_phi3.vi", "r", encoding="utf-8") as hyp_file:
    hypotheses = [line.strip().split() for line in hyp_file.readlines()]

# Định dạng lại cho corpus_bleu
# references phải là list của list các bản tham chiếu (ở đây chỉ có 1)
references = [[ref] for ref in references]

# Tính BLEU
smooth = SmoothingFunction().method1
bleu_score = corpus_bleu(references, hypotheses, smoothing_function=smooth)

print(f"BLEU score: {bleu_score * 100:.2f}")
