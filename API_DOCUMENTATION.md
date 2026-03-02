# Medical Chatbot API Documentation

## Overview

The Medical Chatbot provides both a web interface and REST API endpoints for medical consultation and file analysis.

## Base URL

```
http://localhost:8080
```

## Web Interface

### Chat Interface
- **URL**: `http://localhost:8080`
- **Description**: Interactive web chat interface with file upload capabilities
- **Features**:
  - Text-based medical consultation
  - File upload for medical document analysis
  - Real-time chat with medical assistant

## API Endpoints

### 1. Text-based Medical Consultation

#### POST /get
Send a medical question and receive a comprehensive response.

**Request:**
```
POST /get
Content-Type: application/x-www-form-urlencoded

msg=Your+medical+question+here
```

**Response:**
```
Plain text response with medical information and advice
```

**Example:**
```bash
curl -X POST http://localhost:8080/get \
  -d "msg=What are the symptoms of diabetes?"
```

### 2. File Upload for Medical Analysis

#### POST /upload
Upload medical files (images, PDFs) for analysis and receive extracted text with AI-powered insights.

**Request:**
```
POST /upload
Content-Type: multipart/form-data

file: [binary file data]
```

**Supported File Types:**
- Images: JPG, JPEG, PNG, BMP, TIFF
- Documents: PDF

**Response:**
```json
{
  "success": true,
  "filename": "medical_report.jpg",
  "extracted_text": "Extracted text content...",
  "analysis": "AI-generated analysis with medical insights..."
}
```

**Example:**
```bash
curl -X POST http://localhost:8080/upload \
  -F "file=@medical_report.jpg"
```

### 3. Programmatic File Analysis API

#### POST /api/analyze
API endpoint for programmatic file analysis with detailed response structure.

**Request:**
```
POST /api/analyze
Content-Type: multipart/form-data

file: [binary file data]
```

**Response:**
```json
{
  "success": true,
  "filename": "xray_image.png",
  "file_type": "png",
  "extracted_text_length": 1500,
  "extracted_text_preview": "First 500 characters of extracted text...",
  "analysis": "Detailed AI analysis...",
  "disclaimer": "Educational purposes only disclaimer..."
}
```

**Example:**
```bash
curl -X POST http://localhost:8080/api/analyze \
  -F "file=@xray_image.png"
```

## Error Responses

All endpoints return appropriate HTTP status codes and error messages:

```json
{
  "success": false,
  "error": "Detailed error description"
}
```

## Common Error Codes

- **400**: Bad request (missing file, invalid file type)
- **500**: Internal server error
- **413**: File too large (max 16MB)

## File Upload Guidelines

### Supported Formats
- **Images**: JPG, JPEG, PNG, BMP, TIFF
- **Documents**: PDF

### File Size Limits
- Maximum file size: 16MB
- Recommended size: Under 5MB for optimal OCR performance

### Best Practices for Medical Images
1. **Clear Images**: Ensure images are clear and not blurry
2. **Good Lighting**: Avoid glare and shadows on documents
3. **Flat Surface**: Place documents flat when scanning
4. **High Resolution**: Use highest quality settings available
5. **Text Orientation**: Keep text horizontal for better OCR accuracy

### Types of Medical Files Supported
- **Medical Reports**: Lab results, diagnostic reports
- **Prescriptions**: Medication prescriptions and instructions
- **X-rays and Scans**: Medical imaging (note: visual analysis limited)
- **Doctor's Notes**: Handwritten or typed medical notes
- **Insurance Documents**: Medical insurance forms and documents
- **Health Records**: Personal health records and summaries

## Response Format

### Medical Consultation Responses
Responses include:
- Comprehensive medical information
- Practical self-care tips
- When to seek professional help
- Educational disclaimer

### File Analysis Responses
Responses include:
- Extracted text from the document
- AI-generated analysis of medical content
- Key findings and observations
- Recommendations for professional consultation

## Important Disclaimers

1. **Educational Purpose**: All responses are for educational purposes only
2. **Not Medical Advice**: Information should not replace professional medical advice
3. **Consult Professionals**: Always consult qualified healthcare providers
4. **OCR Limitations**: Text extraction may have errors, especially with poor quality images
5. **Emergency Care**: Seek immediate medical attention for emergencies

## Integration Examples

### JavaScript (Fetch API)
```javascript
// Text consultation
fetch('/get', {
  method: 'POST',
  headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
  body: 'msg=What+are+symptoms+of+flu?'
}).then(response => response.text()).then(data => console.log(data));

// File upload
const formData = new FormData();
formData.append('file', fileInput.files[0]);

fetch('/upload', {
  method: 'POST',
  body: formData
}).then(response => response.json()).then(data => console.log(data));
```

### Python (requests)
```python
import requests

# Text consultation
response = requests.post('http://localhost:8080/get', 
                        data={'msg': 'What are symptoms of flu?'})
print(response.text)

# File upload
with open('medical_report.pdf', 'rb') as f:
    files = {'file': f}
    response = requests.post('http://localhost:8080/upload', files=files)
    print(response.json())
```

## Troubleshooting

### Common Issues

1. **File Upload Fails**
   - Check file size (must be under 16MB)
   - Verify file format is supported
   - Ensure good image quality

2. **Poor OCR Results**
   - Use higher quality images
   - Ensure text is clear and readable
   - Avoid glare and shadows
   - Keep documents flat when scanning

3. **API Timeouts**
   - Large files may take longer to process
   - Check internet connection
   - Try with smaller files

4. **Cohere API Errors**
   - Verify API key is valid
   - Check API usage limits
   - Ensure stable internet connection

## Support

For technical issues or questions about the API:
1. Check the application logs for detailed error messages
2. Verify all dependencies are installed correctly
3. Ensure the Cohere API key is valid and has sufficient credits
4. Test with sample files to isolate issues