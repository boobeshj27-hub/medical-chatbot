from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
import os
import re
import cohere
import uuid
from werkzeug.utils import secure_filename

from src.helper import download_embeddings, load_pdf_file, text_split, process_uploaded_file
from langchain_community.vectorstores import FAISS

# --------------------------------------------------
# App setup
# --------------------------------------------------
app = Flask(__name__)
load_dotenv()

# --------------------------------------------------
# Cohere Setup
# --------------------------------------------------
cohere_api_key = os.getenv("COHERE_API_KEY")

if not cohere_api_key:
    raise ValueError("Cohere API key not found in environment variables")

cohere_client = cohere.Client(cohere_api_key)

# --------------------------------------------------
# Embeddings
# --------------------------------------------------
embeddings = download_embeddings()

# --------------------------------------------------
# FAISS Vector Store
# --------------------------------------------------
DATA_PATH = "data"
FAISS_PATH = "faiss_index"

if not os.path.exists(FAISS_PATH):
    print("Creating FAISS index...")
    documents = load_pdf_file(DATA_PATH)
    text_chunks = text_split(documents)
    vector_store = FAISS.from_documents(text_chunks, embeddings)
    vector_store.save_local(FAISS_PATH)
else:
    print("Loading existing FAISS index...")
    vector_store = FAISS.load_local(
        FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

retriever = vector_store.as_retriever(search_kwargs={"k": 5})


# --------------------------------------------------
# Answer Function (Enhanced FAISS-based)
# --------------------------------------------------
def retrieval_only_answer(query: str) -> str:
    """Generate comprehensive medical answer using retrieved documents"""
    
    try:
        # Retrieve relevant documents
        docs = retriever.invoke(query)

        if not docs or not docs[0].page_content.strip():
            return (
                "I don't have information about this in the medical database. "
                "Please consult with a qualified healthcare professional for accurate medical advice."
            )

        # Combine retrieved context
        context = " ".join([d.page_content.strip() for d in docs if d.page_content])
        context = re.sub(r'\s+', ' ', context)[:2000]

        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', context)
        clean_sentences = [
            s.strip() for s in sentences 
            if len(s.strip()) > 20 and len(s.strip()) < 400
        ]

        if not clean_sentences:
            return (
                "I found some information but it's not clear enough to provide a proper answer. "
                "Please consult a healthcare professional."
            )

        # Use Cohere to generate a comprehensive response based on the retrieved context
        try:
            # Create a prompt for Cohere to generate a detailed medical response
            prompt = f"""You are a knowledgeable medical assistant. Based on the following medical information, provide a comprehensive and helpful response to the user's query:

User Query: "{query}"

Medical Context: {context[:1500]}

Please provide:
1. A clear explanation of what this condition/symptom might be
2. Common causes and contributing factors
3. Practical self-care tips and home remedies
4. When to seek professional medical attention
5. General wellness advice

Important: This is for educational purposes only. Always recommend consulting a healthcare professional for personalized medical advice.

Please structure your response with clear sections and use emojis to make it more readable. Keep the response informative but not alarmist."""
            
            # Call Cohere API
            response = cohere_client.generate(
                model='command-r-plus',
                prompt=prompt,
                max_tokens=800,
                temperature=0.7,
                k=0,
                p=0.75,
                frequency_penalty=0,
                presence_penalty=0,
                stop_sequences=None,
                return_likelihoods='NONE'
            )
            
            # Extract the response text
            cohere_answer = response.generations[0].text.strip()
            
            # Add comprehensive disclaimer
            disclaimer = """
            
⚕️ Important Disclaimer:
This information is for educational purposes only and should not replace professional medical advice, diagnosis, or treatment. Always consult with a qualified healthcare provider for any health concerns or before starting any new treatment regimen. If you're experiencing severe symptoms, seek immediate medical attention."""
            
            return cohere_answer + disclaimer
            
        except Exception as cohere_error:
            # Fallback to the original detailed response if Cohere fails
            answer_lines = []
            
            # Check if the query is about being sick and provide helpful tips
            query_lower = query.lower()
            if any(word in query_lower for word in ['sick', 'ill', 'feeling bad', 'not feeling well', 'unwell']):
                answer_lines.append("I'm sorry to hear you're not feeling well. Here are some general tips that may help:\n")
                
                # Provide practical advice based on common symptoms
                if any(word in query_lower for word in ['fever', 'temperature', 'hot']):
                    answer_lines.append("🌡️ For fever:")
                    answer_lines.append("- Rest and stay hydrated")
                    answer_lines.append("- Use a cool compress on your forehead")
                    answer_lines.append("- Take acetaminophen or ibuprofen if needed (follow dosage instructions)")
                    answer_lines.append("- Monitor your temperature regularly\n")
                
                if any(word in query_lower for word in ['cough', 'cold', 'flu', 'sneeze']):
                    answer_lines.append("🤧 For cold/flu symptoms:")
                    answer_lines.append("- Drink plenty of fluids (water, herbal tea, soup)")
                    answer_lines.append("- Use a humidifier to ease congestion")
                    answer_lines.append("- Gargle with warm salt water for sore throat")
                    answer_lines.append("- Get adequate rest and sleep\n")
                
                if any(word in query_lower for word in ['stomach', 'nausea', 'vomit', 'diarrhea']):
                    answer_lines.append("🤢 For stomach issues:")
                    answer_lines.append("- Stay hydrated with small sips of water or electrolyte drinks")
                    answer_lines.append("- Eat bland foods like toast, rice, or bananas")
                    answer_lines.append("- Avoid dairy, fatty foods, and caffeine")
                    answer_lines.append("- Rest and avoid strenuous activity\n")
                
                # General wellness tips
                answer_lines.append("💡 General wellness tips:")
                answer_lines.append("- Get plenty of rest and sleep")
                answer_lines.append("- Stay hydrated (8-10 glasses of water daily)")
                answer_lines.append("- Eat nutritious, easy-to-digest foods")
                answer_lines.append("- Monitor your symptoms and keep track of any changes")
                answer_lines.append("- Practice good hygiene (wash hands frequently)\n")
                
                # When to seek medical attention
                answer_lines.append("⚠️ Seek medical attention if you experience:")
                answer_lines.append("- High fever (above 103°F/39.4°C) lasting more than 3 days")
                answer_lines.append("- Difficulty breathing or shortness of breath")
                answer_lines.append("- Severe pain or persistent symptoms")
                answer_lines.append("- Signs of dehydration (dry mouth, dizziness, little urine)")
                answer_lines.append("- Symptoms that worsen or don't improve after 3-5 days\n")
                
                answer_lines.append("⚕️ Important: This is general advice only. For personalized medical care, please consult a healthcare professional who can examine you and provide appropriate treatment.")
                return "\n".join(answer_lines)
            
            # If not about being sick, use the retrieved information with more detail
            if len(clean_sentences) > 0:
                # First paragraph - main information
                if len(clean_sentences) >= 1:
                    first_sentence = clean_sentences[0].strip()
                    if not first_sentence.endswith(('.', '!', '?')):
                        first_sentence += '.'
                    answer_lines.append("Here's what I found about your query:")
                    answer_lines.append(first_sentence)
                    answer_lines.append("")
                
                # Second paragraph - additional details
                if len(clean_sentences) >= 2:
                    second_sentence = clean_sentences[1].strip()
                    if not second_sentence.endswith(('.', '!', '?')):
                        second_sentence += '.'
                    answer_lines.append("Additional information:")
                    answer_lines.append(second_sentence)
                    answer_lines.append("")
                
                # Third paragraph - practical guidance
                if len(clean_sentences) >= 3:
                    third_sentence = clean_sentences[2].strip()
                    if not third_sentence.endswith(('.', '!', '?')):
                        third_sentence += '.'
                    answer_lines.append("Practical guidance:")
                    answer_lines.append(third_sentence)
                    answer_lines.append("")
                
                # Add more comprehensive advice based on the query
                if 'cough' in query_lower:
                    answer_lines.append("💡 For cough management:")
                    answer_lines.append("- Stay hydrated to thin mucus")
                    answer_lines.append("- Use honey (for adults and children over 1 year)")
                    answer_lines.append("- Try steam inhalation or a humidifier")
                    answer_lines.append("- Avoid irritants like smoke and strong odors")
                    answer_lines.append("- Consider over-the-counter cough suppressants if needed")
                    answer_lines.append("")
                
                if 'fever' in query_lower:
                    answer_lines.append("💡 For fever management:")
                    answer_lines.append("- Rest and stay hydrated")
                    answer_lines.append("- Use cool compresses on forehead and neck")
                    answer_lines.append("- Take acetaminophen or ibuprofen as directed")
                    answer_lines.append("- Wear light clothing and keep room temperature comfortable")
                    answer_lines.append("")
                
                if 'pain' in query_lower:
                    answer_lines.append("💡 For pain relief:")
                    answer_lines.append("- Rest the affected area")
                    answer_lines.append("- Apply heat or cold therapy as appropriate")
                    answer_lines.append("- Consider over-the-counter pain relievers")
                    answer_lines.append("- Practice gentle stretching if muscle-related")
                    answer_lines.append("")
                
                # When to seek medical attention
                answer_lines.append("⚠️ When to consult a healthcare professional:")
                answer_lines.append("- Symptoms persist for more than 3-5 days")
                answer_lines.append("- Symptoms worsen or become severe")
                answer_lines.append("- You experience difficulty breathing")
                answer_lines.append("- High fever that doesn't respond to treatment")
                answer_lines.append("- Severe pain or unusual symptoms")
                answer_lines.append("")
            
            else:
                answer_lines.append("I found some information but it's not clear enough to provide a proper answer.")
                answer_lines.append("Please consult a healthcare professional for personalized advice.")
                answer_lines.append("")

            # Add comprehensive disclaimer
            answer_lines.append("⚕️ Important Disclaimer:")
            answer_lines.append("This information is for educational purposes only and should not replace")
            answer_lines.append("professional medical advice, diagnosis, or treatment. Always consult with")
            answer_lines.append("a qualified healthcare provider for any health concerns or before starting")
            answer_lines.append("any new treatment regimen.")

            return "\n".join(answer_lines)
        
    except Exception as e:
        # Fallback response if retrieval fails
        return (
            "I'm sorry, but I'm having trouble accessing the medical information right now.\n\n"
            "For your health concern about: " + query + "\n\n"
            "Please consider:\n"
            "• Resting and staying hydrated\n"
            "• Monitoring your symptoms\n"
            "• Consulting a healthcare professional for personalized advice\n"
            "• Seeking immediate care if symptoms are severe\n\n"
            "⚕️ This is general guidance only. Always consult a healthcare professional for medical concerns."
        )


# --------------------------------------------------
# File Upload Configuration
# --------------------------------------------------
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf', 'bmp', 'tiff'}

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


# --------------------------------------------------
# Routes
# --------------------------------------------------
@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["POST"])
def chat():
    user_msg = request.form.get("msg", "").strip()
    
    if not user_msg:
        return "Please type a question."
    
    if len(user_msg) > 500:
        return "Your question is too long. Please keep it under 500 characters."
    
    answer = retrieval_only_answer(user_msg)
    return answer


@app.route("/upload", methods=["POST"])
def upload_file():
    """API endpoint for uploading medical files (images, PDFs)"""
    try:
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file provided'
            }), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        if file and allowed_file(file.filename):
            # Generate unique filename
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            
            # Save the file
            file.save(file_path)
            
            # Process the uploaded file
            extracted_text = process_uploaded_file(file_path)
            
            if extracted_text.startswith("Error") or extracted_text.startswith("Could not"):
                return jsonify({
                    'success': False,
                    'error': extracted_text
                }), 400
            
            # Generate medical analysis using Cohere
            try:
                prompt = f"""You are a medical assistant analyzing a patient's uploaded medical document. 
Based on the following extracted text from their medical file, provide a comprehensive analysis:

Extracted Text: {extracted_text[:2000]}

Please provide:
1. Summary of the medical information found
2. Key findings or important details
3. Any concerning elements that should be reviewed by a healthcare professional
4. General observations about the type of medical document

Important: This is for educational purposes only. Always recommend consulting a healthcare professional for medical advice.

Please structure your response clearly and use emojis to make it readable."""
                
                response = cohere_client.generate(
                    model='command-r-plus',
                    prompt=prompt,
                    max_tokens=1000,
                    temperature=0.7,
                    k=0,
                    p=0.75,
                    frequency_penalty=0,
                    presence_penalty=0,
                    stop_sequences=None,
                    return_likelihoods='NONE'
                )
                
                analysis = response.generations[0].text.strip()
                
                # Add disclaimer
                disclaimer = """
                
⚕️ Important Disclaimer:
This analysis is for educational purposes only and should not replace professional medical advice, diagnosis, or treatment. The extracted text may contain errors due to OCR limitations. Always consult with a qualified healthcare provider for any health concerns."""
                
                return jsonify({
                    'success': True,
                    'filename': filename,
                    'extracted_text': extracted_text[:1000] + "..." if len(extracted_text) > 1000 else extracted_text,
                    'analysis': analysis + disclaimer
                })
                
            except Exception as cohere_error:
                return jsonify({
                    'success': True,
                    'filename': filename,
                    'extracted_text': extracted_text[:1000] + "..." if len(extracted_text) > 1000 else extracted_text,
                    'analysis': f"Text extracted successfully, but AI analysis failed: {str(cohere_error)}\n\nExtracted text: {extracted_text[:500]}..."
                })
        
        else:
            return jsonify({
                'success': False,
                'error': 'File type not allowed. Please upload JPG, PNG, or PDF files.'
            }), 400
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Upload failed: {str(e)}'
        }), 500


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """API endpoint for programmatic file analysis"""
    try:
        if 'file' not in request.files:
            return jsonify({
                'success': False,
                'error': 'No file provided in request'
            }), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({
                'success': False,
                'error': 'No file selected'
            }), 400
        
        if file and allowed_file(file.filename):
            # Generate unique filename
            filename = secure_filename(file.filename)
            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
            
            # Save the file
            file.save(file_path)
            
            # Process the uploaded file
            extracted_text = process_uploaded_file(file_path)
            
            if extracted_text.startswith("Error") or extracted_text.startswith("Could not"):
                return jsonify({
                    'success': False,
                    'error': extracted_text
                }), 400
            
            # Generate medical analysis using Cohere
            try:
                prompt = f"""Medical document analysis requested. Extracted text: {extracted_text[:2000]}"""
                
                response = cohere_client.generate(
                    model='command-r-plus',
                    prompt=prompt,
                    max_tokens=800,
                    temperature=0.7,
                    k=0,
                    p=0.75,
                    frequency_penalty=0,
                    presence_penalty=0,
                    stop_sequences=None,
                    return_likelihoods='NONE'
                )
                
                analysis = response.generations[0].text.strip()
                
                return jsonify({
                    'success': True,
                    'filename': filename,
                    'file_type': file.filename.rsplit('.', 1)[1].lower(),
                    'extracted_text_length': len(extracted_text),
                    'extracted_text_preview': extracted_text[:500],
                    'analysis': analysis,
                    'disclaimer': 'This analysis is for educational purposes only and should not replace professional medical advice.'
                })
                
            except Exception as cohere_error:
                return jsonify({
                    'success': True,
                    'filename': filename,
                    'extracted_text_length': len(extracted_text),
                    'extracted_text_preview': extracted_text[:500],
                    'analysis': f"Text extracted successfully, but AI analysis failed: {str(cohere_error)}",
                    'disclaimer': 'This analysis is for educational purposes only and should not replace professional medical advice.'
                })
        
        else:
            return jsonify({
                'success': False,
                'error': 'Unsupported file format. Please upload JPG, PNG, or PDF files.'
            }), 400
            
    except Exception as e:
        return jsonify({
            'success': False,
            'error': f'Analysis failed: {str(e)}'
        }), 500


# --------------------------------------------------
# Run server
# --------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)