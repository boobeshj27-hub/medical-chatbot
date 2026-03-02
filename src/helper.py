import os
from typing import List

from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings


# --------------------------------------------------
# Load PDF files from a directory
# --------------------------------------------------
def load_pdf_file(data_dir: str) -> List[Document]:
    """
    Loads all PDF files from the given directory.
    """
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Directory not found: {data_dir}")

    loader = DirectoryLoader(
        data_dir,
        glob="*.pdf",
        loader_cls=PyPDFLoader
    )

    documents = loader.load()

    if not documents:
        raise ValueError("No PDF files found in the specified directory.")

    return documents


# --------------------------------------------------
# Keep only minimal metadata
# --------------------------------------------------
def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    """
    Reduces metadata to only essential fields.
    """
    minimal_docs: List[Document] = []

    for doc in docs:
        minimal_docs.append(
            Document(
                page_content=doc.page_content.strip(),
                metadata={
                    "source": doc.metadata.get("source", "unknown")
                }
            )
        )

    return minimal_docs


# --------------------------------------------------
# Split documents into chunks
# --------------------------------------------------
def text_split(extracted_data: List[Document]) -> List[Document]:
    """
    Splits documents into manageable chunks for embedding.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        separators=["\n\n", "\n", ".", " ", ""]
    )

    split_docs = text_splitter.split_documents(extracted_data)

    if not split_docs:
        raise ValueError("Text splitting failed. No chunks created.")

    return split_docs


# --------------------------------------------------
# Embeddings (Free HuggingFace)
# --------------------------------------------------
def download_embeddings():
    """
    Returns HuggingFace embeddings.
    Downloads model on first run (~90MB).
    Works offline after first download.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={
            "device": "cpu"
        },
        encode_kwargs={
            "normalize_embeddings": True
        }
    )


# Backwards compatibility
download_hugging_face_embeddings = download_embeddings


# --------------------------------------------------
# Image Analysis and OCR
# --------------------------------------------------
def analyze_medical_image(image_path: str) -> str:
    """
    Analyzes medical images (X-rays, scans, reports) and extracts text content.
    """
    try:
        import cv2
        import pytesseract
        from PIL import Image
        import numpy as np
        
        # Read the image
        image = cv2.imread(image_path)
        
        if image is None:
            return "Could not read image file."
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Apply preprocessing for better OCR results
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Apply threshold to get binary image
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Apply morphological operations to clean up the image
        kernel = np.ones((2, 2), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        
        # Extract text using OCR
        text = pytesseract.image_to_string(cleaned, lang='eng')
        
        # Clean up the extracted text
        cleaned_text = ' '.join(text.split())
        
        if not cleaned_text.strip():
            return "No readable text found in the image."
        
        return cleaned_text
        
    except ImportError:
        return "Image analysis libraries not available. Please install pillow, pytesseract, and opencv-python."
    except Exception as e:
        return f"Error analyzing image: {str(e)}"


def process_uploaded_file(file_path: str) -> str:
    """
    Processes uploaded files (images or PDFs) and extracts text content.
    """
    import os
    
    file_extension = os.path.splitext(file_path)[1].lower()
    
    if file_extension in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
        # Process as image
        return analyze_medical_image(file_path)
    
    elif file_extension == '.pdf':
        # Process as PDF
        try:
            from langchain_community.document_loaders import PyPDFLoader
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            
            # Combine all pages
            combined_text = ""
            for doc in documents:
                combined_text += doc.page_content + "\n\n"
            
            return combined_text.strip()
            
        except Exception as e:
            return f"Error processing PDF: {str(e)}"
    
    else:
        return "Unsupported file format. Please upload JPG, PNG, or PDF files."
