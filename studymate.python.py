# studymate_ai_qa_system.py
import os
import PyPDF2
import faiss
import numpy as np
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
import openai
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')

class StudyMateAI:
    """
    An AI-powered PDF-based Q&A system for students
    """
    
    def _init_(self, openai_api_key=None, embedding_model='all-MiniLM-L6-v2'):
        """
        Initialize the StudyMate AI system
        
        Args:
            openai_api_key (str): OpenAI API key for GPT model access
            embedding_model (str): Name of the embedding model to use
        """
        self.openai_api_key = openai_api_key or os.getenv('OPENAI_API_KEY')
        if self.openai_api_key:
            openai.api_key = self.openai_api_key
        
        # Initialize embedding model
        self.embedding_model = HuggingFaceEmbeddings(
            model_name=f"sentence-transformers/{embedding_model}",
            model_kwargs={'device': 'cpu'}
        )
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        
        self.vector_store = None
        self.qa_chain = None
        
    def extract_text_from_pdf(self, pdf_file):
        """
        Extract text from uploaded PDF file
        
        Args:
            pdf_file: Uploaded PDF file object
            
        Returns:
            str: Extracted text from PDF
        """
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            st.error(f"Error extracting text from PDF: {str(e)}")
            return None
    
    def process_and_index_document(self, pdf_file):
        """
        Process PDF document and create vector index
        
        Args:
            pdf_file: Uploaded PDF file object
            
        Returns:
            bool: True if successful, False otherwise
        """
        # Extract text from PDF
        text = self.extract_text_from_pdf(pdf_file)
        if not text:
            return False
        
        # Split text into chunks
        text_chunks = self.text_splitter.split_text(text)
        
        # Create vector store
        self.vector_store = FAISS.from_texts(
            text_chunks, 
            self.embedding_model
        )
        
        # Create QA chain
        self._create_qa_chain()
        
        return True
    
    def _create_qa_chain(self):
        """Create the QA chain for question answering"""
        if not self.vector_store:
            st.error("Vector store not initialized. Please process a document first.")
            return
        
        # Create retriever
        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        
        # Create custom prompt
        prompt_template = """Use the following pieces of context to answer the question at the end. 
        If you don't know the answer, just say that you don't know, don't try to make up an answer.
        Provide a detailed, educational response that would help a student understand the material.

        Context: {context}

        Question: {question}
        
        Answer as if you're a helpful tutor:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template, 
            input_variables=["context", "question"]
        )
        
        # Create QA chain
        if self.openai_api_key:
            # Use OpenAI if API key is available
            llm = OpenAI(
                model_name="gpt-3.5-turbo",
                temperature=0.7,
                max_tokens=1000
            )
        else:
            # Use local model as fallback (would need implementation)
            st.warning("Using simple similarity search as no OpenAI API key was provided")
            return
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": PROMPT},
            return_source_documents=True
        )
    
    def ask_question(self, question):
        """
        Ask a question about the processed document
        
        Args:
            question (str): Question to ask about the document
            
        Returns:
            dict: Answer and source documents
        """
        if not self.qa_chain:
            return {"result": "Please process a PDF document first.", "source_documents": []}
        
        try:
            result = self.qa_chain({"query": question})
            return result
        except Exception as e:
            return {"result": f"Error answering question: {str(e)}", "source_documents": []}
    
    def generate_mcqs(self, num_questions=5):
        """
        Generate multiple choice questions from the document content
        
        Args:
            num_questions (int): Number of MCQs to generate
            
        Returns:
            list: Generated multiple choice questions
        """
        if not self.vector_store:
            return ["Please process a PDF document first."]
        
        try:
            # Get random chunks from the document
            all_texts = self.vector_store.index.reconstruct_n(0, self.vector_store.index.ntotal)
            sample_texts = all_texts[:min(5, len(all_texts))]
            
            mcqs = []
            prompt = f"""Generate {num_questions} multiple choice questions based on the following text content. 
            For each question, provide:
            1. The question
            2. Four possible options (a, b, c, d)
            3. The correct answer
            4. A brief explanation

            Text content: {sample_texts}
            """
            
            if self.openai_api_key:
                response = openai.ChatCompletion.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are an educational content creator."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=2000,
                    temperature=0.7
                )
                mcqs = response.choices[0].message.content.split("\n\n")
            else:
                mcqs = ["OpenAI API key required for MCQ generation."]
            
            return mcqs
        except Exception as e:
            return [f"Error generating MCQs: {str(e)}"]

def main():
    """Main function to run the StudyMate AI system"""
    st.set_page_config(
        page_title="StudyMate AI - PDF Q&A System",
        page_icon="📚",
        layout="wide"
    )
    
    st.title("📚 StudyMate AI - Your PDF Learning Companion")
    st.markdown("""
    Welcome to StudyMate AI! Upload your textbook or study material PDF and ask questions about its content.
    This AI assistant will help you understand your study materials better.
    """)
    
    # Initialize session state
    if 'studymate' not in st.session_state:
        st.session_state.studymate = StudyMateAI()
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        openai_api_key = st.text_input(
            "OpenAI API Key (optional, for enhanced answers):",
            type="password",
            help="Get your API key from https://platform.openai.com/"
        )
        
        if openai_api_key:
            st.session_state.studymate.openai_api_key = openai_api_key
            openai.api_key = openai_api_key
        
        st.markdown("---")
        st.mark("""
        ### How to use:
        1. Upload a PDF document
        2. Wait for processing to complete
        3. Ask questions about the content
        4. Generate practice questions if needed
        """)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload your PDF document", 
        type="pdf",
        help="Textbook, research paper, or any educational PDF"
    )
    
    if uploaded_file is not None:
        with st.spinner("Processing your document..."):
            success = st.session_state.studymate.process_and_index_document(uploaded_file)
            
        if success:
            st.success("✅ Document processed successfully! You can now ask questions.")
            
            # Question input
            question = st.text_input(
                "Ask a question about the document:",
                placeholder="e.g., Explain the main concepts from chapter 3...",
                key="question_input"
            )
            
            if question:
                with st.spinner("Thinking..."):
                    result = st.session_state.studymate.ask_question(question)
                
                st.subheader("Answer:")
                st.write(result["result"])
                
                # Show source documents if available
                if result.get("source_documents"):
                    with st.expander("View source passages"):
                        for i, doc in enumerate(result["source_documents"][:3]):
                            st.markdown(f"*Passage {i+1}:*")
                            st.write(doc.page_content)
                            st.markdown("---")
            
            # MCQ generation section
            st.markdown("---")
            if st.button("🎯 Generate Practice Questions"):
                with st.spinner("Creating practice questions..."):
                    mcqs = st.session_state.studymate.generate_mcqs(num_questions=3)
                
                st.subheader("Practice Questions:")
                for i, mcq in enumerate(mcqs):
                    st.write(f"{i+1}. {mcq}")
                    st.markdown("---")
        else:
            st.error("Failed to process the document. Please try another PDF.")
    else:
        # Show demo and features if no file is uploaded
        st.info("👆 Please upload a PDF document to get started.")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("📖 Study Smarter")
            st.markdown("""
            - Ask questions about your textbooks
            - Get instant, accurate answers
            - Understand complex concepts
            """)
        
        with col2:
            st.subheader("🧠 Enhanced Learning")
            st.markdown("""
            - Generate practice questions
            - Test your knowledge
            - Identify knowledge gaps
            """)
        
        with col3:
            st.subheader("🔍 Research Assistant")
            st.markdown("""
            - Analyze research papers
            - Extract key information
            - Save time on literature review
            """)

if _name_ == "_main_":
    main()