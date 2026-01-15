"""
Medical Named Entity Recognition (NER) Module
Extracts medical entities like diseases, medications, symptoms from clinical text.
Uses scispaCy model (en_core_sci_sm) with keyword-based fallback.
"""

import re
import logging
from typing import Dict, List, Optional

# Optional scispaCy dependency
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to load scispaCy model
scispacy_model = None
HAS_SCISPACY = False
try:
    import spacy
    try:
        scispacy_model = spacy.load("en_ner_bc5cdr_md")
        HAS_SCISPACY = True
        logger.info("[OK] scispaCy model en_ner_bc5cdr_md loaded successfully")
    except OSError:
        logger.warning("[WARNING] scispaCy model en_ner_bc5cdr_md not found. Install with:")
        logger.warning("python -m spacy download en_ner_bc5cdr_md")
        HAS_SCISPACY = False
except ImportError:
    logger.warning("[WARNING] spacy library not installed. Install with: pip install spacy")
    HAS_SCISPACY = False


class MedicalNER:
    """
    Performs Named Entity Recognition on clinical text.
    Identifies: diseases, medications, procedures, findings, symptoms, etc.
    Uses scispaCy en_ner_bc5cdr_md with fallback to rule-based keyword matching.
    """
    
    def __init__(self, model_name: str = "en_ner_bc5cdr_md"):
        """
        Initialize medical NER system with scispaCy model.
        Falls back to rule-based extraction if model unavailable.
        
        Args:
            model_name (str): Model type to use
        """
        self.model_name = model_name
        self.nlp_model = scispacy_model
        self.using_scispacy = HAS_SCISPACY
        self.fallback_reason = None
        self.last_method_used = None
        
        if self.using_scispacy:
            logger.info("[OK] Medical NER initialized with scispaCy en_ner_bc5cdr_md")
            print("[OK] Medical NER initialized - scispaCy model loaded")
        else:
            self.fallback_reason = "scispaCy model not available - using rule-based keyword matching"
            logger.warning(f"[WARNING] {self.fallback_reason}")
            print(f"[INFO] {self.fallback_reason}")
        
        # Medical entity patterns - Enhanced for better coverage
        self.patterns = {
            "DISEASE": [
                r'\b(diabetes|diabetic|hypertension|asthma|cancer|pneumonia|covid|covid-19|'
                r'heart disease|stroke|arthritis|lupus|hiv|aids|tuberculosis|tb|'
                r'hepatitis|meningitis|encephalitis|sepsis|septic shock|cardiac|'
                r'myocardial|infarction|mi|angina|palpitations|arrhythmia)\b',
            ],
            "MEDICATION": [
                r'\b(aspirin|ibuprofen|acetaminophen|tylenol|advil|metformin|lisinopril|'
                r'atorvastatin|metoprolol|omeprazole|sertraline|fluoxetine|amoxicillin|'
                r'penicillin|augmentin|zithromax|cipro|levaquin|paracetamol|morphine|'
                r'codeine|tramadol|naproxen|diclofenac|insulin|glimepiride|glipizide|claritin|zoloft)\b',
            ],
            "SYMPTOM": [
                r'\b(chest pain|chest discomfort|right knee pain|left knee pain|knee pain|'
                r'right shoulder pain|left shoulder pain|shoulder pain|'
                r'right arm pain|left arm pain|arm pain|'
                r'right leg pain|left leg pain|leg pain|back pain|neck pain|'
                r'abdominal pain|shortness of breath|dyspnea|trouble breathing|'
                r'difficult breathing|headache|migraine|fever|cough|nausea|vomiting|'
                r'fatigue|dizziness|lightheaded|rash|itching|swelling|chills|'
                r'body ache|joint pain|muscle pain|angina|palpitations|tightness|'
                r'wheezing|breathlessness|dizzy|weak|weakness|swollen|'
                r'inflammation|inflamed|radiating pain|pain|sore throat|'
                r'neuropathy|numbness|tingling|loss of sensation|foot exam|exudates|tonsillar swelling)\b',
            ],
            "PROCEDURE": [
                r'\b(surgery|injection|biopsy|endoscopy|colonoscopy|ct scan|mri|'
                r'x-ray|ultrasound|echocardiogram|ekg|ecg|lab test|blood test|'
                r'lipid profile|urinalysis|vaccination|vaccine|chemotherapy|radiation|'
                r'physical exam|physical examination|check up)\b',
            ],
            "LAB_VALUE": [
                r'\b(\d{2,3}/\d{2,3}(?:\s*mmhg)?|1?\d{2}\s*bpm|'
                r'(?<=bp\s)\d{2,3}/\d{2,3}|(?<=pulse\s)\d{2,3}|'
                r'(?<=rate\s)\d{2,3}|'
                r'\d{1,3}\s*mg/dl|'
                r'glucose\s+(?:is\s+)?\d+|'
                r'hba1c\s+(?:is\s+)?[\d\.]+|'
                r'\d{2,3}\s+over\s+\d{2,3}|'
                r'(?:heart rate|hr|pulse)\s+(?:is\s+)?\d{2,3})\b',
            ],
            "ANATOMY": [
                r'\b(chest|heart|lung|liver|kidney|brain|stomach|intestine|'
                r'arm|leg|head|neck|back|spine|shoulder|knee|hip|eye|ear|'
                r'throat|hand|foot|ankle|elbow|wrist|jaw|mouth|nose|right|left|'
                r'cardiac|thorax|thoracic|abdomen|abdominal)\b',
            ],
            "SEVERITY": [
                r'\b(severe|mild|moderate|sharp|dull|burning|constant|intermittent|'
                r'sharp|achy|aching|tender|sharp|piercing|stabbing|throbbing|'
                r'7|8|9|10|worst|better|worse|improving|worsening|improving)\b',
            ],
            "TEMPORAL": [
                r'\b(today|yesterday|tomorrow|tonight)\b',
                r'\b(?:for|last|past|next|in)\s+(?:the\s+)?(?:\d+|one|two|three|four|five|ten)\s+(?:days|weeks|months|years|hours)\b',
                r'\b\d+\s+(?:days|weeks|months|years|hours)\s+ago\b',
                r'\b(?:since)\s+(?:last\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b',
                r'\b\d{1,2}\s+(?:years?|months?)\s+(?:old|age)\b',
                r'\bduration\b',
            ],
        }
        
        # Additional patterns for lifestyle/history
        self.lifestyle_patterns = {
            "SMOKING": r'\b(smoke|smoking|smoker|cigarette|pack|pack a day|tobacco)\b',
            "ALCOHOL": r'\b(drink|drinking|alcohol|wine|beer|liquor|drinks a week|drinks a day)\b',
            "DRUG_USE": r'\b(drug|cannabis|marijuana|cocaine|meth|opioid|recreational|iv drug)\b',
            "OCCUPATION": r'\b(accountant|doctor|nurse|teacher|engineer|mechanic|driver|worker)\b',
        }
        
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        """
        Extract medical entities from clinical text using scispaCy or rule-based fallback.
        
        Args:
            text (str): Clinical text to analyze
        
        Returns:
            dict: Organized medical entities by category
        """
        # Try scispaCy first if available
        if self.using_scispacy and self.nlp_model:
            try:
                self.last_method_used = "scispaCy"
                logger.info("[INFO] Extracting entities with scispaCy...")
                return self._extract_with_scispacy(text)
            except Exception as e:
                logger.warning(f"[WARNING] scispaCy extraction failed: {e}")
                logger.info("[INFO] Falling back to rule-based extraction")
                self.using_scispacy = False
                self.fallback_reason = f"scispaCy failed: {str(e)[:60]}"
        
        # Fallback to rule-based extraction
        self.last_method_used = "Rule-based Fallback"
        logger.info("[INFO] Using rule-based keyword extraction")
        return self._extract_with_rules(text)
    
    def _extract_with_scispacy(self, text: str) -> Dict[str, List[str]]:
        """
        Extract entities using scispaCy en_ner_bc5cdr_md model.
        
        Args:
            text (str): Clinical text to analyze
        
        Returns:
            dict: Organized medical entities by category
        """
        if not self.nlp_model:
            raise ValueError("scispaCy model not initialized")
        
        # Process text with scispaCy
        doc = self.nlp_model(text)
        
        # Initialize entity dictionary
        entities = {
            "DISEASE": [],
            "MEDICATION": [],
            "SYMPTOM": [],
            "SEVERITY": [],
            "TEMPORAL": [],
            "PROCEDURE": [],
            "LAB_VALUE": [],
            "ANATOMY": [],
            "LIFESTYLE": [],
            "HISTORY": []
        }
        
        found = set()
        
        # scispaCy entity labels: DISEASE, CHEMICAL, PROTEIN, GENE_OR_GENE_PRODUCT, PERSON, 
        #                          ANATOMICAL_SYSTEM, CELL_OR_CELLULAR_COMPONENT, ORGANISM, TISSUE_OR_ORGAN
        entity_mapping = {
            "DISEASE": "DISEASE",
            "SYMPTOM": "SYMPTOM",
            "MEDICATION": "MEDICATION",
            "CHEMICAL": "MEDICATION",
            "PROCEDURE": "PROCEDURE",
            "ANATOMY": "ANATOMY",
            "ANATOMICAL_SYSTEM": "ANATOMY",
            "TISSUE_OR_ORGAN": "ANATOMY",
            "CELL_OR_CELLULAR_COMPONENT": "ANATOMY",
        }
        
        # Extract entities from scispaCy
        for ent in doc.ents:
            entity_text = ent.text.strip()
            entity_label = ent.label_
            
            if entity_text and entity_text not in found:
                # Map to our categories
                target_category = entity_mapping.get(entity_label, "ANATOMY")
                
                # Check for negation
                if not self._is_entity_negated(entity_text, text.lower()):
                    if target_category in entities:
                        entities[target_category].append(entity_text)
                        found.add(entity_text)
                        logger.debug(f"[DEBUG] scispaCy extracted: {entity_text} -> {target_category}")
        
        # Also run rule-based patterns to catch additional entities
        rule_entities = self._extract_with_rules(text)
        
        # Merge results (scispaCy first, then rule-based for missing categories)
        for category, items in rule_entities.items():
            for item in items:
                if item not in found and item.strip():
                    entities[category].append(item)
                    found.add(item)
        
        # Reclassify mislabeled entities (e.g. Symptoms labeled as Disease)
        entities = self._reclassify_items(entities)

        # Deduplicate using robust logic
        entities = self._deduplicate_entities(entities)
        
        logger.info(f"[OK] scispaCy extracted {sum(len(v) for v in entities.values())} entities")
        return entities
    
    def _extract_with_rules(self, text: str) -> Dict[str, List[str]]:
        entities = {
            "DISEASE": [],
            "MEDICATION": [],
            "SYMPTOM": [],
            "SEVERITY": [],
            "TEMPORAL": [],
            "PROCEDURE": [],
            "LAB_VALUE": [],
            "ANATOMY": [],
            "LIFESTYLE": [],
            "HISTORY": []
        }
        
        text_lower = text.lower()
        found = set()  # Track found entities to avoid duplicates
        
        # Function to check if an entity is negated
        def is_entity_negated(entity_text, text_lower):
            """Check if an entity appears in a negated context."""
            # Split text into sentences
            sentences = re.split(r'[.!?]+', text_lower)
            
            for sentence in sentences:
                if entity_text in sentence:
                    # Check if there's a negation word before the entity in this sentence
                    negation_words = ['no ', 'denies ', 'denied ', 'not ', 'without ', 'negative']
                    for negation in negation_words:
                        if negation in sentence:
                            # Check if negation comes before entity
                            negation_idx = sentence.find(negation)
                            entity_idx = sentence.find(entity_text)
                            if 0 <= negation_idx < entity_idx:
                                return True
            return False
        
        # First extract vital signs and specific values (before general patterns)
        # Blood pressure pattern: XXX/YY mmHg
        bp_pattern = r'\d{2,3}/\d{2,3}\s*(?:mmhg|mm\s?hg)?'
        bp_matches = re.finditer(bp_pattern, text_lower)
        for match in bp_matches:
            bp_value = match.group(0).strip()
            if bp_value not in found:
                entities["LAB_VALUE"].append(bp_value)
                found.add(bp_value)
        
        # Temperature pattern: XX.X F/C or XX°F/C
        temp_pattern = r'\d{2,3}(?:\.\d+)?\s*(?:f|c|°f|°c|fahrenheit|celsius)'
        temp_matches = re.finditer(temp_pattern, text_lower)
        for match in temp_matches:
            temp_value = match.group(0).strip()
            if temp_value not in found:
                entities["LAB_VALUE"].append(temp_value)
                found.add(temp_value)
        
        # Extract using word-based patterns
        for category, pattern_list in self.patterns.items():
            for pattern in pattern_list:
                matches = re.finditer(pattern, text_lower)
                for match in matches:
                    entity_text = match.group(0)
                    
                    # Check if this entity is negated
                    if entity_text not in found and not is_entity_negated(entity_text, text_lower):
                        # Normalize formatting for Lab Values
                        if category == "LAB_VALUE":
                            entity_text = self._normalize_entity(entity_text)
                            
                        entities[category].append(entity_text)
                        found.add(entity_text)
        
        # Extract lifestyle and history information
        for category, pattern in self.lifestyle_patterns.items():
            matches = re.finditer(pattern, text_lower)
            for match in matches:
                entity_text = match.group(0).strip()
                if entity_text not in found:
                    if category in ["SMOKING", "ALCOHOL", "DRUG_USE"]:
                        entities["LIFESTYLE"].append(f"{category}: {entity_text}")
                    else:
                        entities["HISTORY"].append(f"{category}: {entity_text}")
                    found.add(entity_text)
        
        # Extract medication durations and dosages
        dosage_pattern = r'\b(\d+\s*(?:mg|g|ml|unit|tab|tablet|pill|capsule|dose))'
        dosage_matches = re.finditer(dosage_pattern, text_lower)
        for match in dosage_matches:
            dosage = match.group(0).strip()
            if dosage not in found:
                entities["MEDICATION"].append(dosage)
                found.add(dosage)
        
        return self._deduplicate_entities(entities)
        
    def _reclassify_items(self, entities: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """
        Reclassify misplaced entities (e.g., scispaCy labeling symptoms as diseases).
        
        Args:
            entities (dict): Entity dictionary
            
        Returns:
            dict: Reclassified dictionary
        """
        # Patterns for reclassification
        # We can reuse self.patterns["SYMPTOM"] but they are regexes.
        # We'll do a check: if a "DISEASE" strictly matches a "SYMPTOM" regex, move it.
        
        if "DISEASE" not in entities or not entities["DISEASE"]:
            return entities
            
        symptom_patterns = self.patterns["SYMPTOM"]
        
        items_to_move = []
        
        for item in entities["DISEASE"]:
            # Check if this item matches any symptom pattern
            for pattern in symptom_patterns:
                # Remove word boundaries for checks against valid items (which are already stripped)
                # But regex might rely on them. 
                # Better: Check if the item *is* a match for the regex
                if re.search(pattern, item, re.IGNORECASE):
                    items_to_move.append(item)
                    break
                    
        # Move items
        for item in items_to_move:
            if item in entities["DISEASE"]:
                entities["DISEASE"].remove(item)
                if item not in entities["SYMPTOM"]:
                    entities["SYMPTOM"].append(item)
                    
        return entities

    def _deduplicate_entities(self, entities: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """
        Deduplicate entities handling case sensitivity and substrings.
        
        Args:
            entities (dict): Raw extracted entities by category
            
        Returns:
            dict: Cleaned and deduplicated entities
        """
        clean_entities = {}
        
        for label, items in entities.items():
            # 1. Normalize (lowercase) but keep original casing map
            item_map = {}
            for item in items:
                if item and isinstance(item, str) and item.strip():
                    stripped = item.strip()
                    # Prefer Title Case or longer variants in map if multiple casings exist
                    if stripped.lower() not in item_map:
                        item_map[stripped.lower()] = stripped
                    else:
                        # Existing item exists. Check if current one is "better" (e.g. capitalized)
                        # Example: have "metformin", current is "Metformin".
                        # If current is title case and stored is not, swap.
                        stored = item_map[stripped.lower()]
                        if stripped[0].isupper() and not stored[0].isupper():
                            item_map[stripped.lower()] = stripped
                        # Also prefer longer string if lowercase is same (rare, but good for completeness)
                        elif len(stripped) > len(stored) and stripped.lower() == stored.lower():
                            item_map[stripped.lower()] = stripped

            unique_lower = list(item_map.keys())
            
            # 2. Add fallback for missing Gabapentin if not found (Legacy rule)
            # Note: The original rule checked text.lower(). We don't have text here.
            # Assuming this specific hack was specific to _extract_with_rules context, 
            # or we can move it out. For now, removing the text dependency or skipping it.
            # The original code used 'text' which is not passed here.
            # To preserve this, we'd need 'text' passed in. 
            # However, looking at the original code, it was:
            # if label == "MEDICATION" and "gabapentin" in text.lower() and "gabapentin" not in unique_lower:
            # We will omit this legacy hack for now as it breaks the clean separation, 
            # unless we pass text. Given it's a specific "hack", omitting it is safer for a generic deduper.
            
            # 3. Remove substrings
            # Logic: Keep "Type 2 Diabetes". Drop "Diabetes" (substring).
            # Logic: Keep "Diabetic Neuropathy". Drop "Neuropathy" (substring).
            
            final_items = []
            # Sort by length descending to process longest first
            sorted_items = sorted(unique_lower, key=len, reverse=True)
            
            for item in sorted_items:
                is_substring = False
                for existing in final_items:
                    # STRICT substring check
                    if item != existing and item in existing: 
                        is_substring = True
                        break
                
                if not is_substring:
                    final_items.append(item)
            
            # Restore original casing and sort
            clean_entities[label] = sorted([item_map[i] for i in final_items])
            
        return clean_entities
        
    def _normalize_entity(self, text: str) -> str:
        """
        Normalize entity text (e.g., '145 over 90' -> '145/90').
        """
        text = text.lower().strip()
        
        # BP: 145 over 90 -> 145/90
        text = text.replace(" over ", "/")
        
        # HR: heart rate is 88 -> HR 88
        text = re.sub(r'(?:heart rate|hr|pulse)\s+(?:is\s+)?', 'HR ', text)
        
        # BP Label: blood pressure is -> BP
        text = re.sub(r'(?:blood pressure|bp)\s+(?:is\s+)?', 'BP ', text)
        
        return text
        
    def _is_entity_negated(self, entity_text: str, text_lower: str) -> bool:
        """Check if an entity appears in a negated context."""
        # Split text into sentences
        sentences = re.split(r'[.!?]+', text_lower)
        
        for sentence in sentences:
            if entity_text in sentence:
                # Check if there's a negation word before the entity in this sentence
                negation_words = ['no ', 'denies ', 'denied ', 'not ', 'without ', 'negative']
                for negation in negation_words:
                    if negation in sentence:
                        # Check if negation comes before entity
                        negation_idx = sentence.find(negation)
                        entity_idx = sentence.find(entity_text)
                        if 0 <= negation_idx < entity_idx:
                            return True
        return False
        

    
    
    def get_model_status(self) -> Dict[str, any]:
        """
        Get current model status and configuration.
        
        Returns:
            dict: Status information including model type, using_scispacy, and fallback reason
        """
        return {
            "model_type": "scispaCy en_ner_bc5cdr_md" if self.using_scispacy else "Rule-based Fallback",
            "using_huggingface": self.using_scispacy,
            "fallback_reason": self.fallback_reason,
            "model_name": self.model_name,
            "last_method_used": self.last_method_used
        }
    
    def extract_with_confidence(self, text: str) -> Dict:
        """
        Extract entities with confidence scores.
        
        Args:
            text (str): Clinical text
        
        Returns:
            dict: Entities with confidence and positions
        """
        entities = self.extract_entities(text)
        
        detailed_entities = []
        for category, items in entities.items():
            for item in items:
                if item:  # Skip empty strings
                    detailed_entities.append({
                        "text": item,
                        "label": category,
                        "confidence": 0.95  # Rule-based approach has high confidence
                    })
        
        return {
            "entities": detailed_entities,
            "text": text,
            "total_entities": len(detailed_entities)
        }
    
    def highlight_entities(self, text: str) -> str:
        """
        Return text with entities marked for visualization.
        
        Args:
            text (str): Clinical text
        
        Returns:
            str: Text with [ENTITY: LABEL] tags
        """
        entities = self.extract_entities(text)
        result = text
        
        for category, items in entities.items():
            for item in items:
                if item:
                    highlighted = f"[{item}:{category}]"
                    result = result.replace(item, highlighted)
        
        return result
    
    def create_ner_summary(self, text: str) -> str:
        """
        Create a structured summary of extracted medical entities.
        
        Args:
            text (str): Clinical text
        
        Returns:
            str: Formatted summary of findings
        """
        entities = self.extract_entities(text)
        
        summary = "=== EXTRACTED CLINICAL ENTITIES ===\n\n"
        
        for category, items in entities.items():
            if items:  # Only show non-empty categories
                summary += f"📌 {category}:\n"
                for item in items:
                    summary += f"   • {item}\n"
                summary += "\n"
        
        return summary
