"""
SOAP Note Formatter Module
Converts extracted medical data into SOAP structured format:
S - Subjective (patient complaints, history)
O - Objective (findings, measurements, test results)
A - Assessment (diagnosis, interpretation)
P - Plan (treatment recommendations)
"""

from datetime import datetime
from typing import Dict, List, Any
import re


class SOAPFormatter:
    """Formats clinical data into standard SOAP note structure."""
    
    def __init__(self):
        """Initialize SOAP formatter with medical templates."""
        self.timestamp = datetime.now()
    
    def format_soap_note(self, subjective: str, objective: Any, 
                        entities: Dict[str, List[str]], full_text: str = "") -> Dict[str, Any]:
        """
        Create structured SOAP note from clinical data.
        
        Args:
            subjective (str): Patient complaints and history
            objective (dict): Clinical findings and measurements
            entities (dict): Extracted medical entities
            full_text (str): Original clinical text for regex extraction
        
        Returns:
            dict: Structured SOAP note with S, O, A, P sections
        """
        
        # S - SUBJECTIVE: What patient reports
        subjective_section = self._format_subjective(subjective, entities)
        
        # O - OBJECTIVE: What was measured/found
        # Ensure objective is converted to string if dict
        objective_str = str(objective) if isinstance(objective, dict) else str(objective)
        objective_section = self._format_objective(objective_str, entities, full_text=full_text)
        
        # A - ASSESSMENT: Clinical interpretation
        assessment_section = self._format_assessment(entities, objective)
        
        # P - PLAN: Treatment and follow-up
        plan_section = self._format_plan(entities)
        
        return {
            "S": subjective_section,
            "O": objective_section,
            "A": assessment_section,
            "P": plan_section,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
            "full_note": self._combine_soap_sections(
                subjective_section, objective_section, 
                assessment_section, plan_section
            )
        }
    
    def _format_subjective(self, subjective_text: str, 
                          entities: Dict[str, List[str]]) -> str:
        """
        Format subjective section from patient input.
        
        Args:
            subjective_text (str): Patient's chief complaint
            entities (dict): Extracted symptoms
        
        Returns:
            str: Formatted subjective section
        """
        section = ""
        
        # Get symptoms and make them concise
        symptoms = entities.get("SYMPTOM", [])
        if symptoms:
            # Remove duplicates and join
            unique_symptoms = list(dict.fromkeys(symptoms))  # Preserve order, remove dupes
            symptoms_str = ", ".join(unique_symptoms[:5])  # Limit to 5 symptoms
            section += f"<strong>Chief Complaint:</strong> {symptoms_str}\n\n"
        
        # Add brief HPI from subjective text (AI Summary)
        # Use full summary as it is already condensed
        hpi = subjective_text.strip()
        section += f"<strong>History of Present Illness:</strong>\n{hpi}\n"
        
        return section
    
    def _format_objective(self, objective_text: str, entities: Dict[str, List[str]], full_text: str = "") -> str:
        """Format objective section with vitals and findings."""
        section = ""
        
        # 1. Vitals Extraction (Enhanced)
        vitals = {
            "Temperature": None,
            "Heart Rate": None,
            "Blood Pressure": None,
            "Respiratory Rate": None, 
            "SpO2": None,
            "Weight": None,
            "Height": None,
            "BMI": None
        }
        
        # Combined text for search (Objective text + Full Text)
        search_text = (objective_text + " " + full_text).lower()
        
        # Blood Pressure Regex (e.g., 120/80, 138/88, 145 over 90)
        bp_match = re.search(r'\b(\d{2,3}(?:/|\s+over\s+)\d{2,3})\b', search_text)
        if bp_match:
            vitals["Blood Pressure"] = bp_match.group(1).replace(" over ", "/") + " mmHg"
        
        # Heart Rate (e.g., HR 80, pulse 80, 80 bpm, heart rate of 98)
        # Matches: "heart rate of 98", "hr: 98", "pulse is 98"
        hr_match = re.search(r'(?:hr|heart rate|pulse)\s*(?:is|:|of|at)?\s*(\d{2,3})', search_text)
        if hr_match:
            vitals["Heart Rate"] = hr_match.group(1) + " bpm"
            
        # Temperature (e.g., temp 101.2, temperature of 101.2)
        temp_match = re.search(r'(?:temp|temperature)\s*(?:is|:|of|at)?\s*(\d{2,3}(?:\.\d)?)', search_text)
        if temp_match:
            vitals["Temperature"] = temp_match.group(1) + "°F" # Defaulting to F, could be C

        section += "<strong>Vital Signs:</strong>\n"
        for k, v in vitals.items():
            if v:
                section += f"  • {k}: {v}\n"
            elif k in ["Blood Pressure", "Heart Rate", "Temperature"]:
                 section += f"  • {k}: [Not recorded in input]\n"
        
        section += "\n"
        
        # Physical examination findings
        if entities.get("FINDING"):
            section += "<strong>Physical Examination:</strong>\n"
            for finding in entities["FINDING"]:
                section += f"  • {finding}\n"
            section += "\n"
        
        # Lab/Imaging results
        if entities.get("LAB_VALUE"):
            section += "<strong>Laboratory Results:</strong>\n"
            for lab in entities["LAB_VALUE"]:
                section += f"  • {lab}\n"
            section += "\n"
        
        # Anatomical findings
        if entities.get("ANATOMY"):
            section += "<strong>Anatomical Assessment:</strong>\n"
            for anatomy in entities["ANATOMY"]:
                section += f"  • {anatomy}\n"
            section += "\n"
        
        return section
    
    def _format_assessment(self, entities: Dict[str, List[str]], 
                          objective_data: Dict[str, Any]) -> str:
        """
        Format assessment section with diagnosis.
        
        Args:
            entities (dict): Identified diagnoses
            objective_data (dict): Clinical findings
        
        Returns:
            str: Formatted assessment section
        """
        section = ""
        
        # Check for cardiac symptoms to make diagnosis more specific
        symptoms = entities.get("SYMPTOM", [])
        has_chest_pain = any(s.lower() in ["chest pain", "chest discomfort", "angina"] for s in symptoms)
        has_exertional = any("exertional" in s.lower() for s in symptoms)
        
        # Primary diagnosis - make it specific based on symptoms
        if has_chest_pain:
            if has_exertional:
                section += "<strong>Primary Diagnosis:</strong>\n  • Exertional chest discomfort - suspected cardiac etiology\n\n"
            else:
                section += "<strong>Primary Diagnosis:</strong>\n  • Chest pain/discomfort\n\n"
        elif entities.get("DISEASE"):
            section += "<strong>Primary Diagnosis:</strong>\n"
            for disease in entities["DISEASE"][:3]:  # Limit to top 3
                section += f"  • {disease}\n"
            section += "\n"
        else:
            section += "<strong>Primary Diagnosis:</strong>\n  • Chest discomfort requiring cardiac workup\n\n"
        
        # Clinical findings summary
        lab_values = entities.get("LAB_VALUE", [])
        if lab_values:
            section += "<strong>Key Findings:</strong>\n"
            for finding in lab_values[:3]:
                section += f"  • {finding}\n"
            section += "\n"
        
        return section
    
    def _format_plan(self, entities: Dict[str, List[str]]) -> str:
        """
        Format treatment plan section.
        
        Args:
            entities (dict): Identified medications and procedures
        
        Returns:
            str: Formatted plan section
        """
        section = ""
        
        # Procedures/Tests
        procedures = entities.get("PROCEDURE", [])
        if procedures:
            section += "<strong>Diagnostic Tests:</strong>\n"
            for proc in procedures[:5]:  # Limit to 5 procedures
                section += f"  • {proc}\n"
            section += "\n"
        else:
            section += "<strong>Diagnostic Tests:</strong>\n  • Pending clinical assessment\n\n"
        
        # Medications
        if entities.get("MEDICATION"):
            section += "<strong>Medications:</strong>\n"
            for med in entities["MEDICATION"][:3]:
                section += f"  • {med}\n"
            section += "\n"
        
        section += "<strong>Follow-up:</strong>\n  • Pending test results and clinical response\n"
        
        # Procedures/Interventions
        if entities.get("PROCEDURE"):
            section += "<strong>Procedures/Interventions:</strong>\n"
            for proc in entities["PROCEDURE"]:
                section += f"  • {proc}\n"
            section += "\n"
        else:
            section += "<strong>Procedures/Interventions:</strong>\n  • None recommended at this time\n\n"
        
        # Follow-up
        section += "<strong>Follow-up:</strong>\n"
        section += "  • Schedule follow-up appointment in 2-4 weeks\n"
        section += "  • Patient to monitor symptoms and report changes\n"
        section += "  • Contact office if symptoms worsen\n"
        
        return section
    
    def _combine_soap_sections(self, s: str, o: str, a: str, p: str) -> str:
        """
        Combine all SOAP sections into complete note.
        
        Args:
            s, o, a, p (str): SOAP sections
        
        Returns:
            str: Complete SOAP note
        """
        header = "=" * 60 + "\n"
        header += "CLINICAL SOAP NOTE\n"
        header += f"Generated: {self.timestamp.strftime('%B %d, %Y at %H:%M:%S')}\n"
        header += "=" * 60 + "\n\n"
        
        return header + s + "\n\n" + o + "\n\n" + a + "\n\n" + p
    
    def validate_soap_completeness(self, soap_note: Dict[str, str]) -> Dict[str, Any]:
        """
        Check if SOAP note has all required sections.
        
        Args:
            soap_note (dict): Structured SOAP note
        
        Returns:
            dict: Validation results
        """
        required_sections = ["S", "O", "A", "P"]
        completeness = {}
        
        for section in required_sections:
            if section in soap_note and len(soap_note[section]) > 50:
                completeness[section] = "✓ Complete"
            else:
                completeness[section] = "⚠️ Incomplete"
        
        return {
            "sections": completeness,
            "overall_status": "✓ Ready for review" if all("✓" in v for v in completeness.values()) else "⚠️ Needs completion"
        }


# Example usage
if __name__ == "__main__":
    formatter = SOAPFormatter()
    
    # Sample data
    sample_subjective = "Patient complains of severe headache and fever for 3 days"
    
    sample_objective = {
        "temperature": 38.5,
        "hr": 92,
        "bp": "130/85"
    }
    
    sample_entities = {
        "SYMPTOM": ["headache", "fever", "fatigue"],
        "DISEASE": ["Viral infection"],
        "MEDICATION": ["Acetaminophen"],
        "FINDING": ["elevated temperature"],
        "LAB_VALUE": ["WBC count elevated"],
        "PROCEDURE": ["Rapid strep test"],
        "ANATOMY": []
    }
    
    # Generate SOAP note
    soap_note = formatter.format_soap_note(
        sample_subjective,
        sample_objective,
        sample_entities
    )
    
    print(soap_note["full_note"])
    
    # Validate
    validation = formatter.validate_soap_completeness(soap_note)
    print("\n📋 VALIDATION:")
    for key, value in validation.items():
        print(f"{key}: {value}")
