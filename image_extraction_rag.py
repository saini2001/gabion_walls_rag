import os
import json
import time
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple, Set
import mimetypes
import re
from collections import Counter
import base64
from io import BytesIO
import threading
import fcntl  # For file locking on Unix systems (use msvcrt on Windows)

# File processing libraries
import pandas as pd
import PyPDF2
import pdfplumber
from docx import Document
import docx2txt
from PIL import Image
import email
from email import policy
import extract_msg
import zipfile
import xml.etree.ElementTree as ET
from flask import Flask, render_template, request, jsonify
# OpenAI API
from openai import OpenAI

# For comprehensive image extraction
import openpyxl
try:
    from openpyxl_image_loader import SheetImageLoader
except ImportError:
    SheetImageLoader = None
    
try:
    import fitz  # PyMuPDF for better PDF handling
except ImportError:
    fitz = None

try:
    import pptx
    from pptx import Presentation
except ImportError:
    pptx = None

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------- simple offline topic sketch (optional fallback) ----------
STOPWORDS = {
    "the","a","an","and","or","of","to","in","for","on","at","by","from","with","is","are",
    "was","were","be","been","it","this","that","as","but","if","then","so","than","into",
    "about","over","under","between","within","without","can","could","should","would",
    "will","may","might","not","no","yes","you","we","they","he","she","them","his","her",
    "our","their","i","me","my","your","yours","us","theirs","ours"
}

def extract_main_topics_offline(text: str, top_k: int = 15):
    tokens = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", text.lower())
    tokens = [t for t in tokens if len(t) > 2 and t not in STOPWORDS]
    counts = Counter(tokens)
    return counts.most_common(top_k)

# --------------------------------------------------------------------


class MultiFormatRAGSystem:
    def __init__(self, openai_api_key: str, folder_path: str, output_file: str = "extracted_content.txt"):
        """
        Initialize the RAG system with OpenAI client
        """
        self.folder_path = Path(folder_path)
        self.output_file = output_file
        self.image_paths = []
        self.processed_files = set()  # Track processed files
        self.file_lock = threading.Lock()  # For thread-safe file operations
        self.processing_status = {"current_file": "", "total_processed": 0, "total_files": 0}

        # Configure OpenAI
        self.client = OpenAI(api_key=openai_api_key)
        self.model = "gpt-4o-mini"  # can change to gpt-4.1, gpt-4o, etc.

        # Env-like files and dirs to skip
        self._env_like_suffixes = {".env"}  
        self._env_like_names = {
            ".env", ".env.local", ".env.development", ".env.production",
            ".env.staging", ".env.test", ".env.example", ".envrc"
        }
        self._env_like_dirs = {"env", ".env", "venv", ".venv"}

        # Initialize output file if it doesn't exist
        self._initialize_output_file()

    def _initialize_output_file(self):
        """Initialize the output file with header if it doesn't exist, or load existing processed files"""
        if not Path(self.output_file).exists():
            with open(self.output_file, 'w', encoding='utf-8') as f:
                f.write("EXTRACTED CONTENT\n" + "="*60 + "\n\n")
                f.write(f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Source folder: {self.folder_path.absolute()}\n")
                f.write("="*60 + "\n\n")
            logger.info("Created new output file")
        else:
            self.processed_files = self._get_already_processed_files()
            logger.info(f"Loaded {len(self.processed_files)} already processed files")

    def _get_already_processed_files(self) -> Set[str]:
        """Parse existing output file to find already processed files"""
        processed = set()
        try:
            with open(self.output_file, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Look for file path patterns in the content
            # Pattern matches: "FILE PATH: /path/to/file.ext"
            file_path_pattern = r'FILE PATH: (.+?)(?:\n|$)'
            matches = re.findall(file_path_pattern, content, re.MULTILINE)
            
            for match in matches:
                try:
                    file_path = Path(match.strip())
                    if file_path.exists():
                        processed.add(str(file_path.absolute()))
                except Exception as e:
                    logger.warning(f"Could not process file path from output: {match} - {e}")
                    
        except Exception as e:
            logger.error(f"Error reading existing output file: {e}")
            
        return processed

    def _append_content_to_file(self, content: str):
        """Thread-safe method to append content to the output file"""
        with self.file_lock:
            try:
                with open(self.output_file, 'a', encoding='utf-8') as f:
                    # Use file locking if available (Unix systems)
                    if hasattr(fcntl, 'LOCK_EX'):
                        try:
                            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                            f.write(content + "\n" + "-"*80 + "\n")
                            fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                        except:
                            f.write(content + "\n" + "-"*80 + "\n")
                    else:
                        f.write(content + "\n" + "-"*80 + "\n")
                    f.flush()  # Ensure content is written to disk
            except Exception as e:
                logger.error(f"Error writing to output file: {e}")

    def _update_processing_status(self, current_file: str = None, increment_processed: bool = False):
        """Update processing status for frontend"""
        with self.file_lock:
            if current_file:
                self.processing_status["current_file"] = current_file
            if increment_processed:
                self.processing_status["total_processed"] += 1

    def _should_skip(self, file_path: Path) -> bool:
        """Return True if the file is an env file or inside an env-like directory."""
        name = file_path.name.lower()

        # --- File checks ---
        if name in self._env_like_names:
            return True
        if name.startswith(".env."):
            return True
        if file_path.suffix.lower() in self._env_like_suffixes:
            return True

        # --- Directory checks ---
        for parent in file_path.parents:
            if parent.name.lower() in self._env_like_dirs:
                return True

        return False

    def _is_already_processed(self, file_path: Path) -> bool:
        """Check if a file has already been processed"""
        return str(file_path.absolute()) in self.processed_files

    def _encode_image_to_base64(self, image_path: Path) -> str:
        """Encode image to base64 for OpenAI API"""
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            logger.error(f"Error encoding image {image_path}: {e}")
            return ""

    def _encode_pil_image_to_base64(self, pil_image: Image.Image) -> str:
        """Encode PIL Image to base64 for OpenAI API"""
        try:
            buffer = BytesIO()
            # Convert to RGB if necessary
            if pil_image.mode in ("RGBA", "P"):
                pil_image = pil_image.convert("RGB")
            pil_image.save(buffer, format="JPEG")
            return base64.b64encode(buffer.getvalue()).decode('utf-8')
        except Exception as e:
            logger.error(f"Error encoding PIL image: {e}")
            return ""

    def _ocr_with_chatgpt(self, image_path: Path = None, pil_image: Image.Image = None, source_file_path: str = None) -> str:
        """Perform OCR using ChatGPT Vision API"""
        try:
            base64_image = ""
            if image_path:
                base64_image = self._encode_image_to_base64(image_path)
                source_info = f"Image from file: {image_path}"
            elif pil_image:
                base64_image = self._encode_pil_image_to_base64(pil_image)
                source_info = f"Embedded image from: {source_file_path or 'Unknown source'}"
            
            if not base64_image:
                return ""

            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"Please extract all text content from this image using OCR. Provide only the extracted text without any additional commentary. {source_info}"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ]

            response = self.client.chat.completions.create(
                model="gpt-4o-mini",  # Use vision-capable model
                messages=messages,
                max_tokens=1000
            )
            
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OCR error: {e}")
            return ""

    def _extract_images_from_excel(self, file_path: Path) -> List[Tuple]:
        """Extract embedded images from Excel file"""
        images_data = []
        try:
            # Method 1: Using openpyxl_image_loader
            if SheetImageLoader:
                workbook = openpyxl.load_workbook(file_path)
                
                for sheet_name in workbook.sheetnames:
                    sheet = workbook[sheet_name]
                    
                    try:
                        image_loader = SheetImageLoader(sheet)
                        
                        # Get all image coordinates
                        for cell in sheet._images:
                            try:
                                pil_image = image_loader.get(cell.anchor._from.col, cell.anchor._from.row)
                                if pil_image:
                                    images_data.append((pil_image, f"{file_path}::{sheet_name}::Cell({cell.anchor._from.col},{cell.anchor._from.row})"))
                            except Exception as e:
                                logger.warning(f"Could not extract image from {sheet_name}: {e}")
                                
                    except Exception as e:
                        logger.warning(f"Could not load images from sheet {sheet_name}: {e}")
            
            # Method 2: Direct extraction from workbook
            try:
                workbook = openpyxl.load_workbook(file_path)
                for sheet_name in workbook.sheetnames:
                    sheet = workbook[sheet_name]
                    if hasattr(sheet, '_images') and sheet._images:
                        for idx, img in enumerate(sheet._images):
                            try:
                                image_stream = BytesIO(img._data())
                                pil_image = Image.open(image_stream)
                                images_data.append((pil_image, f"{file_path}::{sheet_name}::EmbeddedImage_{idx}"))
                            except Exception as e:
                                logger.warning(f"Could not process embedded image: {e}")
            except Exception as e:
                logger.error(f"Error in direct Excel image extraction: {e}")
                            
        except Exception as e:
            logger.error(f"Error extracting images from Excel {file_path}: {e}")
            
        return images_data

    def _extract_images_from_docx(self, file_path: Path) -> List[Tuple]:
        """Extract embedded images from DOCX file"""
        images_data = []
        try:
            doc = Document(file_path)
            
            # Method 1: Extract from document relationships
            for rel_id, rel in doc.part.rels.items():
                if "image" in rel.target_ref:
                    try:
                        image_part = rel.target_part
                        image_stream = BytesIO(image_part.blob)
                        pil_image = Image.open(image_stream)
                        images_data.append((pil_image, f"{file_path}::EmbeddedImage::{rel_id}"))
                    except Exception as e:
                        logger.warning(f"Could not extract image from DOCX: {e}")
            
            # Method 2: Parse as ZIP file to find media
            try:
                with zipfile.ZipFile(file_path, 'r') as zip_file:
                    for zip_info in zip_file.infolist():
                        if zip_info.filename.startswith('word/media/'):
                            try:
                                image_data = zip_file.read(zip_info.filename)
                                image_stream = BytesIO(image_data)
                                pil_image = Image.open(image_stream)
                                images_data.append((pil_image, f"{file_path}::MediaFolder::{zip_info.filename}"))
                            except Exception as e:
                                logger.warning(f"Could not extract image from ZIP: {e}")
            except Exception as e:
                logger.warning(f"Could not process DOCX as ZIP: {e}")
                        
        except Exception as e:
            logger.error(f"Error extracting images from DOCX {file_path}: {e}")
            
        return images_data

    def _extract_images_from_pptx(self, file_path: Path) -> List[Tuple]:
        """Extract embedded images from PPTX file"""
        images_data = []
        try:
            if pptx:
                presentation = Presentation(file_path)
                
                for slide_idx, slide in enumerate(presentation.slides):
                    for shape_idx, shape in enumerate(slide.shapes):
                        if hasattr(shape, 'image'):
                            try:
                                image_stream = BytesIO(shape.image.blob)
                                pil_image = Image.open(image_stream)
                                images_data.append((pil_image, f"{file_path}::Slide{slide_idx}::Shape{shape_idx}"))
                            except Exception as e:
                                logger.warning(f"Could not extract image from PPTX: {e}")
            
            # Alternative method: Parse as ZIP
            try:
                with zipfile.ZipFile(file_path, 'r') as zip_file:
                    for zip_info in zip_file.infolist():
                        if zip_info.filename.startswith('ppt/media/'):
                            try:
                                image_data = zip_file.read(zip_info.filename)
                                image_stream = BytesIO(image_data)
                                pil_image = Image.open(image_stream)
                                images_data.append((pil_image, f"{file_path}::MediaFolder::{zip_info.filename}"))
                            except Exception as e:
                                logger.warning(f"Could not extract PPTX image: {e}")
            except Exception as e:
                logger.warning(f"Could not process PPTX as ZIP: {e}")
                        
        except Exception as e:
            logger.error(f"Error extracting images from PPTX {file_path}: {e}")
            
        return images_data

    def _extract_images_from_pdf(self, file_path: Path) -> List[Tuple]:
        """Extract embedded images from PDF file"""
        images_data = []
        
        # Method 1: Using PyMuPDF (fitz) - more robust
        if fitz:
            try:
                pdf_document = fitz.open(file_path)
                
                for page_num in range(pdf_document.page_count):
                    page = pdf_document[page_num]
                    image_list = page.get_images()
                    
                    for img_idx, img in enumerate(image_list):
                        try:
                            xref = img[0]
                            pix = fitz.Pixmap(pdf_document, xref)
                            
                            if pix.n - pix.alpha < 4:  # GRAY or RGB
                                img_data = pix.tobytes("png")
                                image_stream = BytesIO(img_data)
                                pil_image = Image.open(image_stream)
                                images_data.append((pil_image, f"{file_path}::Page{page_num+1}::Image{img_idx+1}"))
                            
                            pix = None
                        except Exception as e:
                            logger.warning(f"Could not extract PDF image: {e}")
                
                pdf_document.close()
                        
            except Exception as e:
                logger.error(f"Error using PyMuPDF for {file_path}: {e}")
        
        # Method 2: Using pdfplumber as fallback
        else:
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page_num, page in enumerate(pdf.pages, 1):
                        if hasattr(page, 'images'):
                            for img_idx, img in enumerate(page.images):
                                # Note: pdfplumber doesn't directly give us image data
                                # This is more of a placeholder for image locations
                                images_data.append((None, f"{file_path}::Page{page_num}::ImagePlaceholder{img_idx+1}"))
                                
            except Exception as e:
                logger.error(f"Error extracting images from PDF {file_path}: {e}")
            
        return images_data

    def _extract_images_from_email(self, file_path: Path, msg) -> List[Tuple]:
        """Extract images from email attachments"""
        images_data = []
        try:
            if msg.is_multipart():
                for part in msg.iter_parts():
                    if part.get_content_maintype() == 'image':
                        try:
                            image_data = part.get_payload(decode=True)
                            image_stream = BytesIO(image_data)
                            pil_image = Image.open(image_stream)
                            filename = part.get_filename() or f"attachment_{len(images_data)}"
                            images_data.append((pil_image, f"{file_path}::EmailAttachment::{filename}"))
                        except Exception as e:
                            logger.warning(f"Could not extract email image: {e}")
                            
        except Exception as e:
            logger.error(f"Error extracting images from email {file_path}: {e}")
            
        return images_data

    def _extract_images_from_zip(self, file_path: Path) -> List[Tuple]:
        """Extract images from ZIP archives"""
        images_data = []
        image_extensions = {'.png', '.jpg', '.jpeg', '.gif', '.bmp', '.tiff', '.webp'}
        
        try:
            with zipfile.ZipFile(file_path, 'r') as zip_file:
                for zip_info in zip_file.infolist():
                    if Path(zip_info.filename).suffix.lower() in image_extensions:
                        try:
                            image_data = zip_file.read(zip_info.filename)
                            image_stream = BytesIO(image_data)
                            pil_image = Image.open(image_stream)
                            images_data.append((pil_image, f"{file_path}::ZipFile::{zip_info.filename}"))
                        except Exception as e:
                            logger.warning(f"Could not extract ZIP image: {e}")
                            
        except Exception as e:
            logger.error(f"Error extracting images from ZIP {file_path}: {e}")
            
        return images_data

    def _extract_images_from_any_format(self, file_path: Path) -> List[Tuple]:
        """Universal image extraction method for any file format"""
        images_data = []
        
        ext = file_path.suffix.lower()
        
        # Excel files
        if ext in ['.xlsx', '.xls']:
            images_data.extend(self._extract_images_from_excel(file_path))
        
        # Word documents
        elif ext in ['.docx']:
            images_data.extend(self._extract_images_from_docx(file_path))
        
        # PowerPoint presentations
        elif ext in ['.pptx', '.ppt']:
            images_data.extend(self._extract_images_from_pptx(file_path))
        
        # PDF files
        elif ext == '.pdf':
            images_data.extend(self._extract_images_from_pdf(file_path))
        
        # ZIP archives and Office files (which are ZIP-based)
        elif ext in ['.zip', '.docx', '.xlsx', '.pptx']:
            try:
                images_data.extend(self._extract_images_from_zip(file_path))
            except:
                pass  # Already handled by specific methods above
        
        # Email files will be handled in their respective extraction methods
        
        return images_data

    # ----------------- Enhanced Extraction methods (now write directly to file) -----------------
    def extract_xlsx_content(self, file_path: Path):
        """Extract Excel content and write directly to output file"""
        try:
            excel_file = pd.ExcelFile(file_path)
            content = f"EXCEL FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            # Extract text content
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                content += f"\nSHEET: {sheet_name}\n{'-'*30}\n"
                content += df.to_string(index=False) + "\n"
            
            # Extract embedded images
            print(f"[EXTRACT] EXCEL IMAGES => {file_path.name}")
            images = self._extract_images_from_any_format(file_path)
            
            if images:
                content += f"\nEMBEDDED IMAGES FOUND: {len(images)}\n{'-'*30}\n"
                for idx, (pil_image, source_info) in enumerate(images, 1):
                    print(f"[EXTRACT][OCR] calling for embedded image {idx} from {file_path.name}")
                    if pil_image:
                        ocr_text = self._ocr_with_chatgpt(pil_image=pil_image, source_file_path=source_info)
                        if ocr_text.strip():
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}):\n{ocr_text}\n"
                            print(f"[EXTRACT][OCR] OK embedded image {idx} from {file_path.name} len={len(ocr_text)}")
                        else:
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}): <no text detected>\n"
                            print(f"[EXTRACT][OCR] EMPTY embedded image {idx} from {file_path.name}")
                    else:
                        content += f"\nEMBEDDED IMAGE {idx} (Source: {source_info}): <could not process>\n"
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS EXCEL: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading Excel file {file_path}: {e}")

    def extract_pdf_content(self, file_path: Path):
        """Extract PDF content and write directly to output file"""
        try:
            content = f"PDF FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            # Extract text content
            try:
                with pdfplumber.open(file_path) as pdf:
                    for page_num, page in enumerate(pdf.pages, 1):
                        text = page.extract_text()
                        if text:
                            content += f"\nPAGE {page_num}:\n{text}\n"
            except:
                with open(file_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page_num, page in enumerate(pdf_reader.pages, 1):
                        text = page.extract_text()
                        if text:
                            content += f"\nPAGE {page_num}:\n{text}\n"
            
            # Extract embedded images
            print(f"[EXTRACT] PDF IMAGES => {file_path.name}")
            images = self._extract_images_from_any_format(file_path)
            
            if images:
                content += f"\nEMBEDDED IMAGES FOUND: {len(images)}\n{'-'*30}\n"
                for idx, (pil_image, source_info) in enumerate(images, 1):
                    print(f"[EXTRACT][OCR] calling for embedded image {idx} from {file_path.name}")
                    if pil_image:
                        ocr_text = self._ocr_with_chatgpt(pil_image=pil_image, source_file_path=source_info)
                        if ocr_text.strip():
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}):\n{ocr_text}\n"
                            print(f"[EXTRACT][OCR] OK embedded image {idx} from {file_path.name} len={len(ocr_text)}")
                        else:
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}): <no text detected>\n"
                            print(f"[EXTRACT][OCR] EMPTY embedded image {idx} from {file_path.name}")
                    else:
                        content += f"\nEMBEDDED IMAGE {idx} (Source: {source_info}): <image location detected but extraction failed>\n"
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS PDF: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading PDF file {file_path}: {e}")

    def extract_docx_content(self, file_path: Path):
        """Extract DOCX content and write directly to output file"""
        try:
            content = f"DOCX FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            # Extract text content
            try:
                doc = Document(file_path)
                for para in doc.paragraphs:
                    if para.text.strip():
                        content += para.text + "\n"
                for table in doc.tables:
                    for row in table.rows:
                        row_text = [cell.text.strip() for cell in row.cells]
                        content += " | ".join(row_text) + "\n"
            except:
                text = docx2txt.process(file_path)
                content += text + "\n"
            
            # Extract embedded images
            print(f"[EXTRACT] DOCX IMAGES => {file_path.name}")
            images = self._extract_images_from_any_format(file_path)
            
            if images:
                content += f"\nEMBEDDED IMAGES FOUND: {len(images)}\n{'-'*30}\n"
                for idx, (pil_image, source_info) in enumerate(images, 1):
                    print(f"[EXTRACT][OCR] calling for embedded image {idx} from {file_path.name}")
                    if pil_image:
                        ocr_text = self._ocr_with_chatgpt(pil_image=pil_image, source_file_path=source_info)
                        if ocr_text.strip():
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}):\n{ocr_text}\n"
                            print(f"[EXTRACT][OCR] OK embedded image {idx} from {file_path.name} len={len(ocr_text)}")
                        else:
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}): <no text detected>\n"
                            print(f"[EXTRACT][OCR] EMPTY embedded image {idx} from {file_path.name}")
                    else:
                        content += f"\nEMBEDDED IMAGE {idx} (Source: {source_info}): <could not process>\n"
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS DOCX: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading DOCX file {file_path}: {e}")

    def extract_pptx_content(self, file_path: Path):
        """Extract PPTX content and write directly to output file"""
        try:
            content = f"PPTX FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            # Extract text content
            if pptx:
                try:
                    presentation = Presentation(file_path)
                    for slide_idx, slide in enumerate(presentation.slides, 1):
                        content += f"\nSLIDE {slide_idx}:\n{'-'*20}\n"
                        for shape in slide.shapes:
                            if hasattr(shape, "text") and shape.text.strip():
                                content += shape.text + "\n"
                except Exception as e:
                    content += f"Could not extract PPTX text: {e}\n"
            else:
                content += "PowerPoint processing not available (install python-pptx)\n"
            
            # Extract embedded images
            print(f"[EXTRACT] PPTX IMAGES => {file_path.name}")
            images = self._extract_images_from_any_format(file_path)
            
            if images:
                content += f"\nEMBEDDED IMAGES FOUND: {len(images)}\n{'-'*30}\n"
                for idx, (pil_image, source_info) in enumerate(images, 1):
                    print(f"[EXTRACT][OCR] calling for embedded image {idx} from {file_path.name}")
                    if pil_image:
                        ocr_text = self._ocr_with_chatgpt(pil_image=pil_image, source_file_path=source_info)
                        if ocr_text.strip():
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}):\n{ocr_text}\n"
                            print(f"[EXTRACT][OCR] OK embedded image {idx} from {file_path.name} len={len(ocr_text)}")
                        else:
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}): <no text detected>\n"
                            print(f"[EXTRACT][OCR] EMPTY embedded image {idx} from {file_path.name}")
                    else:
                        content += f"\nEMBEDDED IMAGE {idx} (Source: {source_info}): <could not process>\n"
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS PPTX: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading PPTX file {file_path}: {e}")

    def extract_zip_content(self, file_path: Path):
        """Extract ZIP content and write directly to output file"""
        try:
            content = f"ZIP FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            # List ZIP contents
            try:
                with zipfile.ZipFile(file_path, 'r') as zip_file:
                    content += "ZIP CONTENTS:\n"
                    for zip_info in zip_file.infolist():
                        content += f"  {zip_info.filename} ({zip_info.file_size} bytes)\n"
            except Exception as e:
                content += f"Could not list ZIP contents: {e}\n"
            
            # Extract embedded images
            print(f"[EXTRACT] ZIP IMAGES => {file_path.name}")
            images = self._extract_images_from_any_format(file_path)
            
            if images:
                content += f"\nEMBEDDED IMAGES FOUND: {len(images)}\n{'-'*30}\n"
                for idx, (pil_image, source_info) in enumerate(images, 1):
                    print(f"[EXTRACT][OCR] calling for embedded image {idx} from {file_path.name}")
                    if pil_image:
                        ocr_text = self._ocr_with_chatgpt(pil_image=pil_image, source_file_path=source_info)
                        if ocr_text.strip():
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}):\n{ocr_text}\n"
                            print(f"[EXTRACT][OCR] OK embedded image {idx} from {file_path.name} len={len(ocr_text)}")
                        else:
                            content += f"\nEMBEDDED IMAGE {idx} OCR (Source: {source_info}): <no text detected>\n"
                            print(f"[EXTRACT][OCR] EMPTY embedded image {idx} from {file_path.name}")
                    else:
                        content += f"\nEMBEDDED IMAGE {idx} (Source: {source_info}): <could not process>\n"
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS ZIP: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading ZIP file {file_path}: {e}")

    def extract_doc_content(self, file_path: Path):
        """Extract DOC content and write directly to output file"""
        try:
            content = f"DOC FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            content += "Note: DOC file processing has limited support. Consider converting to DOCX.\n"
            
            # DOC files may contain images but extraction is limited without specialized tools
            print(f"[EXTRACT] DOC IMAGES => {file_path.name} (limited support)")
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS DOC: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading DOC file {file_path}: {e}")

    def extract_image_content(self, file_path: Path):
        """Extract image content and write directly to output file"""
        try:
            print(f"[EXTRACT] IMAGE => {file_path.name}")
            self.image_paths.append(str(file_path.absolute()))
            
            with Image.open(file_path) as img:
                content = f"IMAGE FILE: {file_path.name}\n{'='*50}\n"
                content += f"FILE PATH: {file_path.absolute()}\n"
                content += f"Format: {img.format}\nSize: {img.size}\nMode: {img.mode}\n\n"
            
            print(f"[EXTRACT][OCR] calling for {file_path.name}")
            ocr_text = self._ocr_with_chatgpt(image_path=file_path)
            if ocr_text.strip():
                content += f"OCR_TEXT:\n{ocr_text}\n"
                print(f"[EXTRACT][OCR] OK {file_path.name} len={len(ocr_text)}")
            else:
                content += "OCR_TEXT:\n<no text detected>\n"
                print(f"[EXTRACT][OCR] EMPTY {file_path.name}")
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
                
        except Exception as e:
            error_content = f"FAILED TO PROCESS IMAGE: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error processing image file {file_path}: {e}")

    def extract_eml_content(self, file_path: Path):
        """Extract EML content and write directly to output file"""
        try:
            content = f"EMAIL FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            with open(file_path, 'rb') as f:
                msg = email.message_from_bytes(f.read(), policy=policy.default)
            
            content += f"From: {msg.get('From', 'N/A')}\nTo: {msg.get('To', 'N/A')}\n"
            content += f"Subject: {msg.get('Subject', 'N/A')}\nDate: {msg.get('Date', 'N/A')}\n\n"
            
            # Extract text content
            if msg.is_multipart():
                for part in msg.iter_parts():
                    if part.get_content_type() == 'text/plain':
                        body = part.get_payload(decode=True)
                        if body:
                            content += body.decode('utf-8', errors='ignore')
            else:
                body = msg.get_payload(decode=True)
                if body:
                    content += body.decode('utf-8', errors='ignore')
            
            # Extract embedded images
            print(f"[EXTRACT] EMAIL IMAGES => {file_path.name}")
            images = self._extract_images_from_email(file_path, msg)
            
            if images:
                content += f"\nEMAIL ATTACHMENTS/IMAGES FOUND: {len(images)}\n{'-'*30}\n"
                for idx, (pil_image, source_info) in enumerate(images, 1):
                    print(f"[EXTRACT][OCR] calling for email image {idx} from {file_path.name}")
                    if pil_image:
                        ocr_text = self._ocr_with_chatgpt(pil_image=pil_image, source_file_path=source_info)
                        if ocr_text.strip():
                            content += f"\nEMAIL IMAGE {idx} OCR (Source: {source_info}):\n{ocr_text}\n"
                            print(f"[EXTRACT][OCR] OK email image {idx} from {file_path.name} len={len(ocr_text)}")
                        else:
                            content += f"\nEMAIL IMAGE {idx} OCR (Source: {source_info}): <no text detected>\n"
                            print(f"[EXTRACT][OCR] EMPTY email image {idx} from {file_path.name}")
                    else:
                        content += f"\nEMAIL IMAGE {idx} (Source: {source_info}): <could not process>\n"
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS EMAIL: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading EML file {file_path}: {e}")

    def extract_msg_content(self, file_path: Path):
        """Extract MSG content and write directly to output file"""
        try:
            content = f"MSG FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            msg = extract_msg.Message(file_path)
            content += f"From: {msg.sender or 'N/A'}\n"
            content += f"To: {', '.join(msg.to) if msg.to else 'N/A'}\n"
            content += f"Subject: {msg.subject or 'N/A'}\nDate: {msg.date or 'N/A'}\n\n"
            if msg.body:
                content += msg.body
            
            # Extract attachments (including images)
            print(f"[EXTRACT] MSG IMAGES => {file_path.name}")
            if hasattr(msg, 'attachments') and msg.attachments:
                image_count = 0
                for attachment in msg.attachments:
                    try:
                        if hasattr(attachment, 'data') and attachment.data:
                            # Check if it's an image
                            attachment_name = getattr(attachment, 'longFilename', 'unknown')
                            if any(ext in attachment_name.lower() for ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp']):
                                image_count += 1
                                try:
                                    image_stream = BytesIO(attachment.data)
                                    pil_image = Image.open(image_stream)
                                    
                                    print(f"[EXTRACT][OCR] calling for MSG attachment {attachment_name}")
                                    ocr_text = self._ocr_with_chatgpt(pil_image=pil_image, source_file_path=f"{file_path}::Attachment::{attachment_name}")
                                    
                                    if ocr_text.strip():
                                        content += f"\nMSG ATTACHMENT OCR ({attachment_name}):\n{ocr_text}\n"
                                        print(f"[EXTRACT][OCR] OK MSG attachment {attachment_name} len={len(ocr_text)}")
                                    else:
                                        content += f"\nMSG ATTACHMENT OCR ({attachment_name}): <no text detected>\n"
                                        print(f"[EXTRACT][OCR] EMPTY MSG attachment {attachment_name}")
                                        
                                except Exception as e:
                                    logger.warning(f"Could not process MSG attachment {attachment_name}: {e}")
                    except Exception as e:
                        logger.warning(f"Could not access MSG attachment: {e}")
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS MSG: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading MSG file {file_path}: {e}")

    def extract_log_content(self, file_path: Path):
        """Extract log content and write directly to output file"""
        try:
            content = f"LOG FILE: {file_path.name}\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                log_content = f.read()
                if len(log_content) > 10000:
                    content += log_content[:10000] + "\n... (truncated)"
                else:
                    content += log_content
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS LOG: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error reading log file {file_path}: {e}")

    def extract_specialized_content(self, file_path: Path):
        """Extract specialized content and write directly to output file"""
        try:
            extension = file_path.suffix.lower()
            content = f"SPECIALIZED FILE: {file_path.name} ({extension})\n{'='*50}\n"
            content += f"FILE PATH: {file_path.absolute()}\n\n"
            
            # Some specialized files might contain images (like CAD files with embedded images)
            # This is a basic implementation - you might need specific libraries for each format
            print(f"[EXTRACT] SPECIALIZED FILE => {file_path.name} (checking for embedded content)")
            
            # Write to file immediately
            self._append_content_to_file(content)
            self.processed_files.add(str(file_path.absolute()))
            
        except Exception as e:
            error_content = f"FAILED TO PROCESS SPECIALIZED: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
            self._append_content_to_file(error_content)
            logger.error(f"Error processing specialized file {file_path}: {e}")

    def process_all_files(self):
        """Process all files with resume capability"""
        if not self.folder_path.exists():
            raise ValueError(f"Folder path {self.folder_path} does not exist")

        extractors = {
            # Office documents
            '.xlsx': self.extract_xlsx_content,
            '.xls': self.extract_xlsx_content,
            '.docx': self.extract_docx_content,
            '.doc': self.extract_doc_content,
            '.pptx': self.extract_pptx_content,
            '.ppt': self.extract_pptx_content,
            
            # PDF
            '.pdf': self.extract_pdf_content,
            
            # Images
            '.png': self.extract_image_content,
            '.jpg': self.extract_image_content,
            '.jpeg': self.extract_image_content,
            '.gif': self.extract_image_content,
            '.bmp': self.extract_image_content,
            '.tiff': self.extract_image_content,
            '.tif': self.extract_image_content,
            '.webp': self.extract_image_content,
            '.svg': self.extract_image_content,
            '.ico': self.extract_image_content,
            
            # Archives
            '.zip': self.extract_zip_content,
            '.rar': self.extract_specialized_content,  # Would need rarfile library
            '.7z': self.extract_specialized_content,   # Would need py7zr library
            
            # Email
            '.eml': self.extract_eml_content,
            '.msg': self.extract_msg_content,
            
            # Text/Log files
            '.log': self.extract_log_content,
            '.txt': self.extract_log_content,
            
            # CAD and specialized formats
            '.dwg': self.extract_specialized_content,
            '.dxf': self.extract_specialized_content,
            '.mac': self.extract_specialized_content,
            '.bak': self.extract_specialized_content,
            '.dwl': self.extract_specialized_content,
            '.dwl2': self.extract_specialized_content,
        }

        # Get all files to process
        all_files = [f for f in self.folder_path.rglob('*') if f.is_file()]
        supported_files = [f for f in all_files if f.suffix.lower() in extractors]
        
        # Filter out already processed files
        files_to_process = [f for f in supported_files 
                           if not self._should_skip(f) 
                           and not self._is_already_processed(f)]
        
        self.processing_status["total_files"] = len(files_to_process)
        
        logger.info(f"Found {len(all_files)} total files")
        logger.info(f"Found {len(supported_files)} supported files") 
        logger.info(f"Already processed: {len(self.processed_files)} files")
        logger.info(f"Files to process: {len(files_to_process)} files")

        processed_count = 0
        for file_path in files_to_process:
            ext = file_path.suffix.lower()
            
            self._update_processing_status(current_file=file_path.name)
            logger.info(f"Processing {file_path.name} ({processed_count + 1}/{len(files_to_process)})")
            
            try:
                extractors[ext](file_path)
                processed_count += 1
                self._update_processing_status(increment_processed=True)
                
                # Small delay to allow other operations
                time.sleep(0.1)
                
            except Exception as e:
                error_content = f"FAILED TO PROCESS: {file_path.name}\n{'='*50}\nFILE PATH: {file_path.absolute()}\nERROR: {str(e)}\n"
                self._append_content_to_file(error_content)
                logger.error(f"Failed to process {file_path}: {e}")

        logger.info(f"Processing complete! Processed {processed_count} new files")
        logger.info(f"Total files now in index: {len(self.processed_files)}")

    # ------------------- Querying methods (unchanged) -------------------
    def query_with_chatgpt_iterative(
        self,
        query: str,
        chunk_chars: int = 80_000,
        max_chunks: int = 200,
        final_offline_topics_if_not_found: bool = True
    ) -> str:
        try:
            with open(self.output_file, 'r', encoding='utf-8') as f:
                full_text = f.read()
        except Exception as e:
            return f"Error reading {self.output_file}: {e}"

        chunks = []
        start = 0
        L = len(full_text)
        while start < L and len(chunks) < max_chunks:
            end = min(start + chunk_chars, L)
            if end < L:
                nl = full_text.rfind("\n", start, end)
                if nl > start + 20000:
                    end = nl
            chunks.append(full_text[start:end])
            start = end
        logger.info(f"Prepared {len(chunks)} chunks")

        for i, chunk in enumerate(chunks, 1):
            logger.info(f"Asking ChatGPT with chunk {i}/{len(chunks)}...")
            system_instruction = (
                "You are a retrieval assistant. Based ONLY on the provided context chunk, "
                "decide if you can fully answer the user query. Respond ONLY with JSON like:\n"
                '{ "answer_found": true/false, "answer": "<text>", "reason": "<text>" }'
            )
            messages = [
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": f"QUERY: {query}\n\nCONTEXT:\n{chunk}"}
            ]
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0
                )
                text = resp.choices[0].message.content.strip()
                parsed = None
                try:
                    parsed = json.loads(text)
                except Exception:
                    start_brace = text.find("{")
                    end_brace = text.rfind("}")
                    if start_brace != -1 and end_brace != -1:
                        parsed = json.loads(text[start_brace:end_brace+1])
                if parsed and parsed.get("answer_found"):
                    return parsed.get("answer", "No answer text")
            except Exception as e:
                logger.error(f"ChatGPT error on chunk {i}: {e}")
                continue

        if final_offline_topics_if_not_found and "topic" in query.lower():
            topics = extract_main_topics_offline(full_text, top_k=15)
            return "Offline topics:\n" + "\n".join([f"- {t} ({c})" for t,c in topics])

        return "No definitive answer found in the documents."

    def get_processing_status(self):
        """Get current processing status for frontend"""
        return self.processing_status

    def run_full_pipeline(self):
        """Run the full pipeline with incremental processing"""
        self.process_all_files()
        return {
            'total_files': len(self.processed_files),
            'image_count': len(self.image_paths),
            'output_file': self.output_file
        }


# Flask App with Status Endpoint
app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')  # Serve the HTML page

@app.route('/ask_query', methods=['POST'])
def ask_query():
    data = request.get_json()
    query = data.get('query', '')

    if not query:
        return jsonify({"error": "No query provided"}), 400

    ans = rag_system.query_with_chatgpt_iterative(query)

    # 🔒 Normalize to a string so the client never sees an object
    if isinstance(ans, (dict, list)):
        ans = json.dumps(ans, ensure_ascii=False, indent=2)
    elif ans is None:
        ans = ""

    return jsonify({"answer": ans})


@app.route('/processing_status', methods=['GET'])
def processing_status():
    """Get current processing status"""
    status = rag_system.get_processing_status()
    return jsonify(status)

@app.route('/start_processing', methods=['POST'])
def start_processing():
    """Start or resume processing in background"""
    def process_in_background():
        try:
            results = rag_system.run_full_pipeline()
            logger.info(f"Background processing completed: {results}")
        except Exception as e:
            logger.error(f"Background processing failed: {e}")
    
    # Start processing in background thread
    thread = threading.Thread(target=process_in_background)
    thread.daemon = True
    thread.start()
    
    return jsonify({"message": "Processing started in background"})


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")  # Pull from environment variable
FOLDER_PATH = "/Users/clarionmixorg/Desktop/Adani Samastipur"
OUTPUT_FILE = "extracted_content.txt"

# Ensure API key is set
if not OPENAI_API_KEY:
    print("Set your OPENAI_API_KEY environment variable.")
    exit(1)

# Initialize the RAG system
rag_system = MultiFormatRAGSystem(
    openai_api_key=OPENAI_API_KEY,
    folder_path=FOLDER_PATH,
    output_file=OUTPUT_FILE
)

if __name__ == '__main__':
    print(f"RAG System initialized with:")
    print(f"  - Folder: {FOLDER_PATH}")  
    print(f"  - Output: {OUTPUT_FILE}")
    print(f"  - Already processed: {len(rag_system.processed_files)} files")
    print(f"  - Ready to process remaining files and answer queries")
    
    # Run server on port 5001
    app.run(debug=True, port=5001)
