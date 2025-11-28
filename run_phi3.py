import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import os
import time
from tqdm import tqdm
import re


os.environ['HF_HOME'] = 'D:/huggingface_cache'
os.environ['HUGGINGFACE_HUB_CACHE'] = 'D:/huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:/huggingface_cache'

class Phi3Refiner:
    def __init__(self, model_size="mini"):
        self.model_size = model_size
        self.model = None
        self.tokenizer = None
        self.pipeline = None
        
        self.model_dict = {
            "mini": "microsoft/Phi-3-mini-4k-instruct",
            "medium": "microsoft/Phi-3-medium-4k-instruct"
        }
        
        # Tạo cache directory nếu chưa tồn tại
        self.cache_dir = "D:/huggingface_cache"
        os.makedirs(self.cache_dir, exist_ok=True)
        print(f" Cache directory: {self.cache_dir}")
        
    def load_model(self):
        """Load Phi-3 model với cache directory tùy chỉnh"""
        print(f" Đang tải Phi-3 {self.model_size}...")
        
        model_name = self.model_dict[self.model_size]
        
        try:
            # Load tokenizer với cache directory
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, 
                trust_remote_code=True,
                cache_dir=self.cache_dir
            )
            
            # Thêm pad token nếu chưa có
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model với cache directory
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                device_map="auto",
                low_cpu_mem_usage=True,
                cache_dir=self.cache_dir
            )
            
            # Tạo pipeline với cấu hình fix lỗi DynamicCache
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            
            print(f" Đã tải thành công Phi-3 {self.model_size}")
            return True
            
        except Exception as e:
            print(f" Lỗi tải model: {e}")
            return False
    
    def refine_translation_phi3(self, english_text: str, vietnamese_translation: str) -> str:
        """Tinh chỉnh bản dịch sử dụng Phi-3 - FIXED VERSION"""
        
        if self.pipeline is None:
            return vietnamese_translation
        
        prompt = self._build_phi3_prompt(english_text, vietnamese_translation)
        
        try:
            # Sử dụng cấu hình generation đơn giản để tránh lỗi DynamicCache
            outputs = self.pipeline(
                prompt,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.3,
                top_p=0.9,
                return_full_text=False,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                # Thêm các tham số để tránh lỗi cache
                use_cache=True  # Đảm bảo use_cache được bật
            )
            
            refined_text = outputs[0]['generated_text'].strip()
            refined_text = self._clean_phi3_output(refined_text)
            
            return refined_text if refined_text else vietnamese_translation
            
        except Exception as e:
            print(f"Lỗi inference: {e}")
            # Fallback: sử dụng phương pháp direct generation
            return self._refine_fallback(en_text, vi_text)
    
    def _refine_fallback(self, english_text: str, vietnamese_translation: str) -> str:
        """Phương pháp fallback không dùng pipeline"""
        try:
            prompt = self._build_phi3_prompt(english_text, vietnamese_translation)
            
            inputs = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
            
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=150,
                    do_sample=True,
                    temperature=0.3,
                    top_p=0.9,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1
                )
            
            # Decode và làm sạch kết quả
            refined_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            refined_text = refined_text.replace(prompt, '').strip()
            refined_text = self._clean_phi3_output(refined_text)
            
            return refined_text if refined_text else vietnamese_translation
            
        except Exception as e:
            print(f"Fallback cũng lỗi: {e}")
            return vietnamese_translation
    
    def _build_phi3_prompt(self, english_text: str, vietnamese_translation: str) -> str:
        return f"""<|user|>
Cải thiện bản dịch tiếng Việt này:

English: {english_text}
Current Vietnamese: {vietnamese_translation}

Chỉ trả về bản dịch đã cải thiện:
<|assistant|>
"""
    
    def _clean_phi3_output(self, text: str) -> str:
        clean_text = re.sub(r'<\|.*?\|>', '', text)
        clean_text = clean_text.strip('"\'').strip()
        
        unwanted_prefixes = [
            "Bản dịch đã cải thiện:",
            "Bản dịch:",
            "Dịch:",
            "Translation:",
            "Improved version:",
        ]
        
        for prefix in unwanted_prefixes:
            if clean_text.startswith(prefix):
                clean_text = clean_text[len(prefix):].strip()
        
        return clean_text

def batch_refine_safe():
    """Xử lý toàn bộ dataset với cơ chế an toàn"""
    
    # Đường dẫn file
    INPUT_FILE = "data/pred.vi"
    OUTPUT_FILE = "data/pred_vi_refined_phi3.vi"
    TEST_EN_FILE = "data/test.en"
    
    # Kiểm tra file tồn tại
    for file in [INPUT_FILE, TEST_EN_FILE]:
        if not os.path.exists(file):
            print(f" File {file} không tồn tại!")
            return
    
    # Khởi tạo Phi-3 refiner
    print(" Khởi tạo Phi-3 Mini")
    refiner = Phi3Refiner("mini")
    
    # Load model
    if not refiner.load_model():
        print(" Không thể tải model")
        return
    
    # Đọc file - TOÀN BỘ dataset
    with open(TEST_EN_FILE, 'r', encoding='utf-8') as f:
        english_texts = [line.strip() for line in f.readlines()]
    
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        vietnamese_translations = [line.strip() for line in f.readlines()]
    
    # Kiểm tra số lượng
    if len(english_texts) != len(vietnamese_translations):
        print(f" Số lượng câu không khớp! EN: {len(english_texts)}, VI: {len(vietnamese_translations)}")
        min_length = min(len(english_texts), len(vietnamese_translations))
        english_texts = english_texts[:min_length]
        vietnamese_translations = vietnamese_translations[:min_length]
    
    refined_translations = []
    improvements_count = 0
    error_count = 0
    
    print(f" Bắt đầu tinh chỉnh {len(english_texts)} câu với Phi-3...")
    
    start_time = time.time()
    
    for i, (en_text, vi_text) in enumerate(tqdm(zip(english_texts, vietnamese_translations), total=len(english_texts))):
        if not en_text.strip() or not vi_text.strip():
            refined_translations.append(vi_text)
            continue
        
        try:
            # Tinh chỉnh với Phi-3 (sử dụng fallback method)
            refined = refiner._refine_fallback(en_text, vi_text)
            
            # Kiểm tra cải thiện
            if refined != vi_text:
                improvements_count += 1
            
            refined_translations.append(refined)
            
            # Hiển thị progress mỗi 50 câu
            if i % 50 == 0 and i > 0:
                elapsed_time = time.time() - start_time
                progress = (i / len(english_texts)) * 100
                print(f"\n Progress: {i}/{len(english_texts)} ({progress:.1f}%)")
                print(f" Thời gian: {elapsed_time/60:.1f} phút")
                print(f" Cải thiện: {improvements_count}")
            
            # Giải phóng bộ nhớ và auto-save mỗi 50 câu
            if i % 50 == 0 and i > 0:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                # Auto-save
                with open(OUTPUT_FILE + ".temp", 'w', encoding='utf-8') as f:
                    for translation in refined_translations:
                        f.write(translation + '\n')
                
        except Exception as e:
            print(f" Lỗi nghiêm trọng tại câu {i}: {e}")
            refined_translations.append(vi_text)
            error_count += 1
    
    # Ghi kết quả cuối cùng
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        for translation in refined_translations:
            f.write(translation + '\n')
    
    # Xóa file temp
    if os.path.exists(OUTPUT_FILE + ".temp"):
        os.remove(OUTPUT_FILE + ".temp")
    
    # Thống kê
    total_time = time.time() - start_time
    print(f"\n HOÀN THÀNH!")
    print(f" Tổng số câu: {len(refined_translations)}")
    print(f" Số câu được cải thiện: {improvements_count}")
    print(f" Tỷ lệ cải thiện: {(improvements_count/len(refined_translations))*100:.1f}%")
    print(f" Số lỗi: {error_count}")
    print(f" Thời gian: {total_time/60:.1f} phút")
    print(f" File kết quả: {OUTPUT_FILE}")

if __name__ == "__main__":
    print(" PHI-3 - FIXED VERSION (No DynamicCache Error)")
    print("=" * 60)
    
    # Kiểm tra dependencies
    try:
        import torch
        import transformers
        print(f" PyTorch version: {torch.__version__}")
        print(f" Transformers version: {transformers.__version__}")
    except ImportError as e:
        print(f" Thiếu dependencies: {e}")
        exit(1)
    
    # Chạy tinh chỉnh
    batch_refine_safe()