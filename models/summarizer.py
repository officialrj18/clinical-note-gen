"""
Summarizer Module
Converts long doctor's notes into concise clinical summaries.
Uses Hugging Face DistilBART (sshleifer/distilbart-cnn-12-6) with rule-based fallback.
"""

import re
import logging
from typing import Optional, Dict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Optional transformers dependency
try:
    from transformers import pipeline as hf_pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    logger.warning("[WARNING] transformers library not installed. Install with: pip install transformers")


class MedicalSummarizer:
    """Summarizes clinical text using Falconsai T5 and rule-based fallback."""
    
    def __init__(self, model_name: Optional[str] = None):
        """
        Initialize the summarizer with Falconsai Medical Summarization model.
        Falls back to rule-based extraction if model loading fails.
        """
        self.model_name = "Falconsai/medical_summarization"
        self.summarizer_pipeline = None
        self.using_hf_model = False
        self.fallback_reason = None
        self.last_method_used = None
        
        # Try to load T5 model
        if HAS_TRANSFORMERS:
            try:
                logger.info(f"[INFO] Loading Medical T5 model ({self.model_name})...")
                print(f"[OK] Initializing Medical Summarizer - loading {self.model_name}...")
                
                self.summarizer_pipeline = hf_pipeline(
                    "summarization",
                    model=self.model_name,
                    device=0 if self._check_gpu_available() else -1  # Use GPU if available
                )
                self.using_hf_model = True
                logger.info("[OK] Falconsai Medical T5 model loaded successfully")
                print("[OK] Medical T5 model loaded - ready for summarization")
            except Exception as e:
                logger.warning(f"[WARNING] Failed to load Summarization model: {e}")
                self.using_hf_model = False
                self.fallback_reason = f"Model loading failed: {str(e)[:80]}"
                print(f"[WARNING] Model loading failed - using rule-based fallback")
                print(f"[INFO] Reason: {self.fallback_reason}")
        else:
            logger.warning("[WARNING] Transformers not available - using rule-based fallback")
            self.fallback_reason = "Transformers library not installed"
            print("[INFO] Using rule-based summarization (transformers not available)")
    
    @staticmethod
    def _check_gpu_available() -> bool:
        """Check if GPU is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except:
            return False
    
    def summarize(self, text: str, max_length: int = 120, min_length: int = 30) -> str:
        """
        Summarize clinical text using DistilBART or rule-based fallback.
        
        Args:
            text (str): Long clinical note from doctor
            max_length (int): Maximum summary length (tokens for DistilBART, words for rule-based)
            min_length (int): Minimum summary length
        
        Returns:
            str: Summarized clinical text
        """
        if not text or len(text.strip()) == 0:
            return ""
        
        # Try DistilBART first if available
        if self.using_hf_model and self.summarizer_pipeline:
            try:
                self.last_method_used = "Falconsai T5"
                return self._summarize_with_t5(text, max_length, min_length)
            except Exception as e:
                logger.warning(f"[WARNING] T5 summarization failed: {e}")
                logger.info("[INFO] Falling back to rule-based summarization")
                self.using_hf_model = False
                self.fallback_reason = f"T5 failed: {str(e)[:60]}"
        
        # Fallback to rule-based extraction
        self.last_method_used = "Rule-based Fallback"
        logger.info("[INFO] Using rule-based extractive summarization")
        return self._summarize_with_rules(text, max_length, min_length)
    
    def _summarize_with_t5(self, text: str, max_length: int = 120, min_length: int = 30) -> str:
        """
        Summarize using Falconsai/medical_summarization (T5).
        
        Args:
            text (str): Clinical text to summarize
            max_length (int): Maximum summary length in tokens
            min_length (int): Minimum summary length in tokens
        
        Returns:
            str: Summarized text
        """
        if not self.summarizer_pipeline:
            raise ValueError("T5 pipeline not initialized")
        
        # Preprocess text - remove conversation markers
        text_cleaned = re.sub(r'^[DP]:\s*', '', text, flags=re.MULTILINE)
        text_cleaned = re.sub(r'\n[DP]:\s*', ' ', text_cleaned)
        
        # T5 works best with token limits
        # For medical notes, we want compression, but not truncation
        input_tokens = len(text_cleaned.split())
        
        # Scaling logic: Short inputs (<150 words) get 90% length to avoid truncation; longer inputs get 50% compression.
        if input_tokens < 150:
            ratio = 0.9
        else:
            ratio = 0.5
            
        max_tokens = min(int(input_tokens * ratio), max_length)
        min_tokens = min(int(input_tokens * 0.2), min_length)
        
        # Ensure min doesn't exceed max
        min_tokens = min(min_tokens, max_tokens)
        
        try:
            # Run T5 inference
            logger.info(f"[INFO] Running T5 on {input_tokens} tokens...")
            
            # T5 typically needs a prefix
            t5_input = "summarize: " + text_cleaned
            
            # For short inputs, ensure min_length isn't too restrictive
            # If input is very short (< 50 words), min_length should be small
            real_min_tokens = min_tokens
            # Ensure max_tokens is valid relative to min
            safe_max_tokens = max(max_tokens, real_min_tokens + 10)
            
            # Configure pipeline with beam search and repetition penalties for high-quality medical summaries
            summary_result = self.summarizer_pipeline(
                t5_input,
                max_new_tokens=safe_max_tokens,
                min_length=real_min_tokens,
                num_beams=5,
                no_repeat_ngram_size=3,
                length_penalty=2.0,
                early_stopping=True,
                do_sample=False,
                truncation=True
            )
            
            summary = summary_result[0]["summary_text"] if summary_result else ""
            
            if summary:
                # Clean up common T5 medical formatting artifacts
                artifacts = [
                    r'^we report a case of\s*',
                    r'^this case report describes\s*',
                    r'^this report describes\s*',
                    r'^this paper describes\s*',
                    r'^summary:\s*',
                    r'^abstract:\s*'
                ]
                cleaned_summary = summary.strip()
                for pattern in artifacts:
                    cleaned_summary = re.sub(pattern, '', cleaned_summary, flags=re.IGNORECASE).strip()
                
                # Capitalize first letter if needed
                if cleaned_summary and cleaned_summary[0].islower():
                    cleaned_summary = cleaned_summary[0].upper() + cleaned_summary[1:]
                    
                logger.info(f"[OK] T5 generated summary ({len(cleaned_summary.split())} words)")
                return cleaned_summary
            else:
                raise ValueError("T5 returned empty summary")
        
        except Exception as e:
            logger.warning(f"[WARNING] DistilBART processing failed: {e}")
            raise
            raise
    
    def _summarize_with_rules(self, text: str, max_length: int = 120, min_length: int = 30) -> str:
        """Rule-based extractive summarization."""
        if not text or len(text.strip()) == 0:
            return ""
        
        # Clean up doctor-patient conversation format
        text_cleaned = re.sub(r'^[DP]:\s*', '', text, flags=re.MULTILINE)
        text_cleaned = re.sub(r'\n[DP]:\s*', ' ', text_cleaned)
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text_cleaned)
        sentences = [s.strip() for s in sentences if s.strip() and len(s.strip().split()) > 2]
        
        if not sentences:
            return text_cleaned[:500]
        
        # Enhanced medical keywords for better scoring
        sentence_scores = {}
        for i, sentence in enumerate(sentences):
            score = 0
            sentence_lower = sentence.lower()
            
            # Priority 1: Chief complaint keywords (highest weight)
            chief_complaint_keywords = [
                'pain', 'chest pain', 'discomfort', 'symptom', 'complaint',
                'trouble', 'difficulty', 'having', 'suffering', 'experiencing'
            ]
            for keyword in chief_complaint_keywords:
                if keyword in sentence_lower:
                    score += 10
            
            # Priority 2: Temporal information
            temporal_keywords = [
                'started', 'began', 'since', 'for', 'during', 'last', 'past',
                'ago', 'when', 'how long', 'night', 'hour', 'day', 'week'
            ]
            for keyword in temporal_keywords:
                if keyword in sentence_lower:
                    score += 8
            
            # Priority 3: Character/severity of symptoms
            character_keywords = [
                'sharp', 'dull', 'burning', 'constant', 'intermittent',
                'severe', 'mild', 'moderate', 'worst', 'worst pain',
                'radiating', 'worsening', 'improving', 'scale',
                '1', '2', '3', '4', '5', '6', '7', '8', '9', '10',
                'achy', 'stabbing', 'throbbing', 'piercing'
            ]
            for keyword in character_keywords:
                if keyword in sentence_lower:
                    score += 8
            
            # Priority 4: Location/anatomy
            location_keywords = [
                'located', 'side', 'left', 'right', 'center', 'back',
                'chest', 'heart', 'arm', 'leg', 'neck', 'head', 'shoulder'
            ]
            for keyword in location_keywords:
                if keyword in sentence_lower:
                    score += 5
            
            # Priority 5: Associated symptoms
            associated_keywords = [
                'also', 'along with', 'accompanied', 'together', 'with',
                'fever', 'chills', 'nausea', 'sweating', 'sweat',
                'breathing', 'shortness', 'lightheaded', 'dizzy', 'dizziness',
                'weakness', 'weak', 'fatigue', 'tired', 'cough'
            ]
            for keyword in associated_keywords:
                if keyword in sentence_lower:
                    score += 6
            
            # Priority 6: Triggers and relievers
            trigger_keywords = [
                'worse', 'worsens', 'makes', 'trigger', 'caused',
                'laying', 'lying', 'sitting', 'standing', 'moving', 'motion',
                'breathing', 'deep breath', 'helps', 'better', 'relief',
                'improve', 'improves', 'improved'
            ]
            for keyword in trigger_keywords:
                if keyword in sentence_lower:
                    score += 5
            
            # Priority 7: History and background
            history_keywords = [
                'history', 'allergies', 'medications', 'condition', 'disease',
                'hospitalized', 'surgery', 'previous', 'past medical', 'family',
                'father', 'mother', 'sibling', 'relative', 'parent'
            ]
            for keyword in history_keywords:
                if keyword in sentence_lower:
                    score += 4
            
            # Boost sentences that are good length
            word_count = len(sentence.split())
            if 8 < word_count < 40:
                score += 2
            
            # Penalize if very short or very long
            if word_count < 4 or word_count > 50:
                score -= 3
            
            sentence_scores[i] = score
        
        # Select top sentences - only the highest-scoring ones (4-5 sentences)
        sorted_sentences = sorted(sentence_scores.items(), 
                                 key=lambda x: x[1], reverse=True)
        # Select fewer, more important sentences
        top_count = min(5, max(3, len(sentences) // 3))  # 3-5 sentences
        top_indices = sorted([idx for idx, _ in sorted_sentences[:top_count]])
        
        # Build summary maintaining order
        summary = ". ".join([sentences[idx] for idx in top_indices])
        
        # Ensure it's within reasonable length
        words = summary.split()
        if len(words) > max_length:
            summary = " ".join(words[:max_length])
        
        # Ensure minimum length
        if len(words) < min_length:
            # If too short, add more sentences
            all_remaining = [idx for idx in range(len(sentences)) if idx not in top_indices]
            for idx in all_remaining[:3]:
                summary += ". " + sentences[idx]
        
        return summary.strip() + "."
    
    def summarize_generative(self, text: str) -> str:
        """
        Create a clinical summary by generating concise text from extracted entities.
        Uses HF model for initial summarization, then applies generative formatting.
        
        Args:
            text (str): Clinical text or doctor-patient conversation
        
        Returns:
            str: Clinically formatted summary sentence
        """
        if not text or len(text.strip()) == 0:
            return ""
        
        # First, get a concise summary (either from HF or rule-based)
        concise_summary = self.summarize(text, max_length=120, min_length=50)
        
        # Trust the model's summary if available
        if concise_summary and len(concise_summary) > 10:
             return concise_summary
        

    
    def _apply_generative_formatting(self, text_lower: str) -> str:
        
        # Extract clinical concepts
        chief_complaints = self._extract_chief_complaint(text_lower)
        symptoms = self._extract_symptoms(text_lower)
        severity = self._extract_severity(text_lower)
        temporal = self._extract_temporal_info(text_lower)
        triggers = self._extract_triggers(text_lower)
        relievers = self._extract_relievers(text_lower)
        
        # Build clinical summary
        summary_parts = []
        
        # Chief complaint
        if chief_complaints:
            summary_parts.append(f"Patient reports {chief_complaints}")
        
        # Temporal info
        if temporal:
            summary_parts.append(f"Started {temporal}")
        
        # Character/severity
        if severity:
            summary_parts.append(f"Described as {severity}")
        
        # Associated symptoms
        if len(symptoms) > 1:
            other_symptoms = [s for s in symptoms if s not in chief_complaints]
            if other_symptoms:
                summary_parts.append(f"Associated with {', '.join(other_symptoms)}")
        
        # Triggers/relievers
        if triggers or relievers:
            factors = []
            if triggers:
                factors.append(f"worsened by {triggers}")
            if relievers:
                factors.append(f"improved by {relievers}")
            if factors:
                summary_parts.append("Pain " + " and ".join(factors))
        
        # Join all parts into concise summary
        summary = ". ".join(summary_parts)
        if summary:
            summary = summary[0].upper() + summary[1:] + "."
        
        return summary
    
    def _extract_chief_complaint(self, text: str) -> str:
        """Extract main complaint from text - look for specific patterns, handle negations."""
        # Check for specific location patterns first (handles "pain in the right knee")
        location_patterns = [
            (r'(?<!no\s)(?<!denies\s)(?<!denied\s)(?<!without\s)(?<!negative\s)\b(right\s+knee\s+pain|right\s+knee|pain.*in.*right\s+knee)', 'right knee pain'),
            (r'(?<!no\s)(?<!denies\s)(?<!denied\s)(?<!without\s)(?<!negative\s)\b(left\s+knee\s+pain|left\s+knee|pain.*in.*left\s+knee)', 'left knee pain'),
            (r'(?<!no\s)(?<!denies\s)(?<!denied\s)(?<!without\s)(?<!negative\s)\b(right\s+shoulder\s+pain|right\s+shoulder|pain.*in.*right\s+shoulder)', 'right shoulder pain'),
            (r'(?<!no\s)(?<!denies\s)(?<!denied\s)(?<!without\s)(?<!negative\s)\b(left\s+shoulder\s+pain|left\s+shoulder|pain.*in.*left\s+shoulder)', 'left shoulder pain'),
            (r'(?<!no\s)(?<!denies\s)(?<!denied\s)(?<!without\s)(?<!negative\s)\b(chest\s+pain|chest\s+discomfort)', 'chest pain'),
            (r'(?<!no\s)(?<!denies\s)(?<!denied\s)(?<!without\s)(?<!negative\s)\b(back\s+pain|abdominal\s+pain|head\s*ache)', 'back pain'),
            # Chronic/Metabolic
            (r'\b(diabetes|diabetic|high\s+sugar|sugar\s+levels?\s+high|blood\s+sugar|fasting\s+around|post\s+lunch)\b', 'diabetes management'),
            (r'\b(hypertension|high\s+bp|high\s+blood\s+pressure)\b', 'hypertension'),
        ]
        
        for pattern, complaint_name in location_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return complaint_name
        
        # Fallback to specific symptom list without location
        specific_complaints = [
            'shortness of breath', 'dyspnea', 'trouble breathing',
            'fever', 'cough', 'nausea', 'vomiting',
            'dizziness', 'weakness', 'fatigue', 'rash', 'swelling', 'diarrhea'
        ]
        
        for complaint in specific_complaints:
            if complaint in text:
                # Check if it's negated
                is_negated = False
                if re.search(r'(?:no|denies|denied|without|negative)\s+' + complaint, text, re.IGNORECASE):
                    is_negated = True
                
                if not is_negated:
                    return complaint
        
        return ''
    
    def _extract_symptoms(self, text: str) -> list:
        """Extract all symptoms mentioned - use pattern matching to find location+symptom."""
        symptoms = []
        
        # Pattern-based symptom extraction (handles separated words)
        symptom_patterns = [
            # Location + pain/swelling patterns
            (r'(?:right|left)?\s*knee.*(?:pain|swelling|swelling\s+around)', 'knee pain'),
            (r'swelling\s+around\s+(?:the\s+)?knee', 'knee swelling'),
            (r'(?:right|left)?\s*shoulder.*pain', 'shoulder pain'),
            (r'(?:right|left)?\s*arm.*pain', 'arm pain'),
            (r'(?:right|left)?\s*leg.*pain', 'leg pain'),
            (r'chest\s+(?:pain|discomfort)(?!\s*\.)', 'chest pain'),  # But not "no chest pain"
            # Direct symptom matching
            (r'(?:shortness\s+of\s+breath|dyspnea|trouble\s+breathing)(?!\s*\.)', 'shortness of breath'),
            (r'(?:dizz|lightheaded)(?!\s*\.)', 'dizziness'),
            # Diabetes/Metabolic
            (r'\b(high\s+sugar|sugar\s+levels?\s+high|elevated\s+glucose|hyperglycemia)\b', 'high blood sugar'),
            (r'\b(low\s+sugar|hypoglycemia|sugar\s+levels?\s+low)\b', 'low blood sugar'),
            (r'\b(polyuria|frequent\s+urination)\b', 'frequent urination'),
            (r'\b(polydipsia|excessive\s+thirst)\b', 'excessive thirst'),
            (r'\b(neuropathy|tingling|numbness)\b', 'neuropathy'),
            (r'\b(blur\w*\s+vision)\b', 'blurred vision'),
        ]
        
        # Only add symptoms that aren't negated
        for pattern, label in symptom_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                # Check if it's negated
                is_negated = bool(re.search(rf'(?:no|denies|denied|without|negative)\s+(?:.*\s+)?{pattern}', text, re.IGNORECASE))
                if not is_negated and label not in symptoms:
                    symptoms.append(label)
        
        return symptoms
    
    def _extract_severity(self, text: str) -> str:
        """Extract severity descriptors."""
        # Look for numerical scale
        scale_match = re.search(r'(\d+)\s*(?:out of 10|/10|on a scale)', text)
        if scale_match:
            return f"{scale_match.group(1)}/10 severity"
        
        # Look for descriptive severity
        severity_words = ['severe', 'sharp', 'mild', 'moderate', 'worst', 'intense', 'constant']
        for word in severity_words:
            if word in text:
                return word
        return ''
    
    def _extract_temporal_info(self, text: str) -> str:
        """Extract when symptoms started with better patterns."""
        # Try to find specific time expressions
        temporal_patterns = [
            (r'since\s+([^.]+?)(?:\.|$)', 'since {0}'),  # "since yesterday"
            (r'(last\s+(?:night|week|month|year|few\s+(?:hours?|days?|weeks?)))', '{0}'),  # "last night"
            (r'(\d+\s+(?:hours?|days?|weeks?|months?)\s+ago)', '{0}'),  # "3 days ago"
            (r'for\s+(\d+\s+(?:hours?|days?|weeks?|months?))', 'for {0}'),  # "for 3 days"
            (r'(yesterday|today|tonight|this morning)', '{0}'),  # "yesterday"
        ]
        
        for pattern, format_str in temporal_patterns:
            match = re.search(pattern, text)
            if match:
                extracted = match.group(1) if '(' in pattern else match.group(0)
                return format_str.format(extracted)
        
        # Fallback
        if 'started' in text or 'began' in text or 'since' in text:
            return 'recently'
        return ''
    
    def _extract_triggers(self, text: str) -> str:
        """Extract what makes symptoms worse."""
        triggers = []
        # Look for "increases/worse/worsens ... when/with" patterns
        trigger_patterns = [
            (r'(?:increases|worse|worsens).*(?:with|when|during|while)\s+(walking|movement|exercise|exertion|activity|breathing|deep breath)', 'walking'),
            (r'deep\s+breath', 'deep breathing'),
            (r'physical\s+activity|exercise', 'physical activity'),
            (r'movement|motion', 'movement'),
            (r'stress', 'stress'),
            (r'eating|food', 'eating'),
            (r'bending|stooping', 'bending'),
            (r'lying\s+down|laying\s+down', 'lying down'),
        ]
        
        for pattern, label in trigger_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                if label not in triggers:
                    triggers.append(label)
        
        return ' and '.join(triggers) if triggers else ''
    
    def _extract_relievers(self, text: str) -> str:
        """Extract what makes symptoms better."""
        relievers = []
        # Look for "improves/better/improves ... with/by" patterns
        reliever_patterns = [
            (r'(?:improves|better|improved|helps|relief).*(?:with|by|when)\s+(rest|sleep|sitting|standing|ibuprofen|medication|medicine|ice|heat|stretching)', 'rest'),
            (r'\b(rest|sleep)\b', 'rest'),
            (r'sitting\s+(?:up|upright)|sit\s+up', 'sitting upright'),
            (r'standing|upright', 'standing'),
            (r'ibuprofen|acetaminophen|aspirin|medication|medicine', 'ibuprofen'),
            (r'\b(ice|heat|massage|stretching|water|hydration)\b', 'rest'),  # Generic reliever
        ]
        
        for pattern, label in reliever_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                if label not in relievers:
                    relievers.append(label)
        
        return ' and '.join(relievers) if relievers else ''
    
    def extract_clinical_sections(self, text: str) -> dict:
        """
        Split text into clinical sections.
        Helps identify Subjective vs Objective information.
        
        Args:
            text (str): Summarized clinical text
        
        Returns:
            dict: Contains 'subjective' and 'objective' sections
        """
        subjective_keywords = ["patient reports", "complains of", "states", "symptoms", 
                              "says", "describes", "notes", "mentions", "denies"]
        objective_keywords = ["finding", "examination", "vital", "lab", "result", 
                             "measured", "observed", "shows", "bp", "hr", "temp"]
        
        subjective = []
        objective = []
        
        sentences = re.split(r'[.!?]+', text)
        
        for sentence in sentences:
            if not sentence.strip():
                continue
            sentence_lower = sentence.lower()
            
            # Classify sentence
            if any(kw in sentence_lower for kw in subjective_keywords):
                subjective.append(sentence.strip())
            elif any(kw in sentence_lower for kw in objective_keywords):
                objective.append(sentence.strip())
            else:
                # Default to subjective if ambiguous
                subjective.append(sentence.strip())
        
        return {
            "subjective": ". ".join(subjective),
            "objective": ". ".join(objective)
        }    
    
    def get_model_status(self) -> Dict[str, any]:
        """
        Get current model status and configuration.
        
        Returns:
            dict: Status information including model type, using_hf, and fallback reason
        """
        return {
            "model_type": "Falconsai T5 Medical" if self.using_hf_model else "Rule-based Fallback",
            "using_huggingface": self.using_hf_model,
            "fallback_reason": self.fallback_reason,
            "model_name": self.model_name,
            "last_method_used": self.last_method_used
        }