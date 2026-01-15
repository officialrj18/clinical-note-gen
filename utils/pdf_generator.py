"""
PDF Report Generator Module
Converts SOAP notes into professional PDF clinical reports.
Uses ReportLab for high-quality PDF generation.
"""

from reportlab.lib.pagesizes import letter, A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib import colors
from reportlab.pdfgen import canvas
from datetime import datetime
import os


class PDFGenerator:
    """
    Generates professional PDF reports from SOAP notes.
    Includes formatting, styling, and metadata.
    """
    
    def __init__(self, output_dir="./reports"):
        """
        Initialize PDF generator.
        
        Args:
            output_dir (str): Directory to save PDF files
        """
        self.output_dir = output_dir
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"✓ Created output directory: {output_dir}")
    
    def _setup_custom_styles(self):
        """Set up custom paragraph styles for medical documents."""
        
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Heading1'],
            fontSize=18,
            textColor=colors.HexColor('#1f4788'),
            spaceAfter=12,
            alignment=1  # Center
        ))
        
        # Section header style
        self.styles.add(ParagraphStyle(
            name='SectionHeader',
            parent=self.styles['Heading2'],
            fontSize=14,
            textColor=colors.HexColor('#2c5aa0'),
            spaceAfter=6,
            spaceBefore=6,
            borderPadding=5
        ))
        
        # Body text style
        self.styles.add(ParagraphStyle(
            name='CustomBody',
            parent=self.styles['BodyText'],
            fontSize=11,
            leading=16,
            alignment=4  # Justify
        ))
    
    def generate_soap_pdf(self, soap_note: dict, patient_info: dict = None) -> str:
        """
        Generate complete PDF report from SOAP note.
        
        Args:
            soap_note (dict): Structured SOAP note with S, O, A, P sections
            patient_info (dict): Optional patient details (name, ID, age, etc.)
        
        Returns:
            str: Path to generated PDF file
        """
        
        # Generate filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"clinical_note_{timestamp}.pdf"
        filepath = os.path.join(self.output_dir, filename)
        
        # Create PDF document
        doc = SimpleDocTemplate(
            filepath,
            pagesize=letter,
            rightMargin=0.75*inch,
            leftMargin=0.75*inch,
            topMargin=0.75*inch,
            bottomMargin=0.75*inch
        )
        
        # Build content
        content = []
        
        # Header
        content.extend(self._build_header(patient_info))
        
        # SOAP Sections
        content.append(Spacer(1, 0.2*inch))
        content.extend(self._build_soap_sections(soap_note))
        
        # Footer
        content.append(Spacer(1, 0.3*inch))
        content.extend(self._build_footer())
        
        # Build PDF
        doc.build(content)
        
        print(f"✓ PDF generated: {filepath}")
        return filepath
    
    def _build_header(self, patient_info: dict = None) -> list:
        """
        Build document header with patient info.
        
        Args:
            patient_info (dict): Patient details
        
        Returns:
            list: Reportlab elements for header
        """
        content = []
        
        # Hospital/Clinic name
        content.append(Paragraph(
            "CLINICAL MEDICAL RECORD",
            self.styles['CustomTitle']
        ))
        
        content.append(Spacer(1, 0.1*inch))
        
        # Patient information table
        if patient_info:
            patient_data = [
                ["Patient Name:", patient_info.get('name', 'N/A')],
                ["Patient ID:", patient_info.get('id', 'N/A')],
                ["Age:", patient_info.get('age', 'N/A')],
                ["Sex:", patient_info.get('sex', 'N/A')]
            ]
        else:
            patient_data = [
                ["Patient Name:", "Not Provided"],
                ["Patient ID:", "N/A"],
                ["Age:", "N/A"],
                ["Sex:", "N/A"]
            ]
        
        patient_table = Table(patient_data, colWidths=[1.5*inch, 2*inch])
        patient_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#e8f0f7')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
            ('GRID', (0, 0), (-1, -1), 1, colors.grey)
        ]))
        
        content.append(patient_table)
        content.append(Spacer(1, 0.1*inch))
        
        # Date and time
        timestamp = datetime.now().strftime("%B %d, %Y at %H:%M:%S")
        content.append(Paragraph(
            f"<b>Date of Visit:</b> {timestamp}",
            self.styles['CustomBody']
        ))
        
        return content
    
    def _build_soap_sections(self, soap_note: dict) -> list:
        """
        Build SOAP sections in PDF.
        
        Args:
            soap_note (dict): SOAP structured data
        
        Returns:
            list: Reportlab elements
        """
        content = []
        
        section_mapping = {
            'S': ('SUBJECTIVE', colors.HexColor('#d4e6f1')),
            'O': ('OBJECTIVE', colors.HexColor('#d5f4e6')),
            'A': ('ASSESSMENT', colors.HexColor('#fdebd0')),
            'P': ('PLAN', colors.HexColor('#ebdef0'))
        }
        
        for key, (title, bg_color) in section_mapping.items():
            if key in soap_note:
                # Section header with background
                header_table = Table([
                    [Paragraph(f"<b>{title}</b>", self.styles['SectionHeader'])]
                ], colWidths=[7*inch])
                
                header_table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, -1), bg_color),
                    ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                    ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                    ('LEFTPADDING', (0, 0), (-1, -1), 10),
                    ('RIGHTPADDING', (0, 0), (-1, -1), 10),
                    ('TOPPADDING', (0, 0), (-1, -1), 8),
                    ('BOTTOMPADDING', (0, 0), (-1, -1), 8)
                ]))
                
                content.append(header_table)
                
                # Section content
                section_text = soap_note[key]
                content.append(Paragraph(
                    self._escape_text(section_text),
                    self.styles['CustomBody']
                ))
                
                content.append(Spacer(1, 0.2*inch))
        
        return content
    
    def _build_footer(self) -> list:
        """
        Build document footer.
        
        Returns:
            list: Reportlab elements for footer
        """
        content = []
        
        content.append(Paragraph(
            "<hr/>",
            self.styles['Normal']
        ))
        
        content.append(Spacer(1, 0.1*inch))
        
        footer_text = """
        <font size=8>
        This document is generated by the AI-Powered Clinical Note Generation System.
        It should be reviewed and approved by a qualified healthcare provider before use.
        <br/><b>CONFIDENTIALITY NOTICE:</b> This medical record contains protected health information.
        </font>
        """
        
        content.append(Paragraph(footer_text, self.styles['Normal']))
        
        return content
    
    def _escape_text(self, text: str) -> str:
        """
        Escape special characters for PDF rendering.
        
        Args:
            text (str): Raw text
        
        Returns:
            str: Escaped text safe for PDF
        """
        # Protect Markdown/HTML bold tags
        # Replaces <strong> or <b> with placeholders
        text = text.replace("<strong>", "###BOLD_START###")
        text = text.replace("</strong>", "###BOLD_END###")
        text = text.replace("<b>", "###BOLD_START###")
        text = text.replace("</b>", "###BOLD_END###")
        
        # Escape special characters
        text = text.replace("&", "&amp;")
        text = text.replace("<", "&lt;")
        text = text.replace(">", "&gt;")
        
        # Restore bold tags (ReportLab uses <b>)
        text = text.replace("###BOLD_START###", "<b>")
        text = text.replace("###BOLD_END###", "</b>")
        
        # Handle newlines
        text = text.replace("\n", "<br/>")
        
        return text
    
    def generate_summary_pdf(self, soap_note: dict, 
                            patient_info: dict = None,
                            include_full: bool = False) -> str:
        """
        Generate a summary/brief version of the SOAP note.
        
        Args:
            soap_note (dict): SOAP data
            patient_info (dict): Patient information
            include_full (bool): Include full text or summary only
        
        Returns:
            str: Path to generated PDF
        """
        
        # Extract brief versions
        brief_soap = {
            'S': self._extract_first_lines(soap_note.get('S', ''), 3),
            'O': self._extract_first_lines(soap_note.get('O', ''), 3),
            'A': self._extract_first_lines(soap_note.get('A', ''), 3),
            'P': self._extract_first_lines(soap_note.get('P', ''), 3)
        }
        
        return self.generate_soap_pdf(brief_soap, patient_info)
    
    def _extract_first_lines(self, text: str, num_lines: int) -> str:
        """
        Extract first N lines from text.
        
        Args:
            text (str): Full text
            num_lines (int): Number of lines to extract
        
        Returns:
            str: First N lines
        """
        lines = text.split('\n')
        return '\n'.join(lines[:num_lines])
    
    def list_generated_reports(self) -> list:
        """
        List all generated PDF reports.
        
        Returns:
            list: PDF file paths
        """
        if not os.path.exists(self.output_dir):
            return []
        
        pdfs = [f for f in os.listdir(self.output_dir) if f.endswith('.pdf')]
        return sorted(pdfs, reverse=True)  # Newest first


# Example usage
if __name__ == "__main__":
    # Sample SOAP note
    sample_soap = {
        'S': 'Patient presents with moderate fever and persistent cough for 5 days. Reports fatigue and body aches. Denies shortness of breath.',
        'O': 'Vital signs: BP 120/80, HR 88, Temp 38.2°C. Physical exam: clear lungs, normal heart sounds. No rashes observed.',
        'A': 'Diagnosis: Viral respiratory infection. Patient stable, no signs of pneumonia.',
        'P': 'Continue supportive care with rest and hydration. Acetaminophen for fever. Follow up in 3 days or if symptoms worsen.'
    }
    
    # Sample patient info
    patient = {
        'name': 'John Doe',
        'id': 'MR-2025-001',
        'age': '45',
        'sex': 'Male'
    }
    
    # Generate PDF
    generator = PDFGenerator()
    pdf_path = generator.generate_soap_pdf(sample_soap, patient)
    print(f"\n✓ Report generated at: {pdf_path}")
    
    # List reports
    reports = generator.list_generated_reports()
    print(f"\n📄 Generated reports:")
    for report in reports:
        print(f"  • {report}")
