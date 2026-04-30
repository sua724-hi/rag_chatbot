import streamlit as st
import io
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ChatMessage
from langchain_core.callbacks.base import BaseCallbackHandler

from dotenv import load_dotenv
load_dotenv()

# handle streaming conversation
class StreamHandler(BaseCallbackHandler):
    def __init__(self, container, initial_text=""):
        self.container = container
        self.text = initial_text

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.text += token
        self.container.markdown(self.text)

# Function to extract text from an PDF file
from pdfminer.high_level import extract_text

def get_pdf_text(filename):
    raw_text = extract_text(filename)
    return raw_text

# document preprocess
def process_uploaded_file(uploaded_file):
    # Load document if file is uploaded
    if uploaded_file is not None:
        # loader
        raw_text = get_pdf_text(uploaded_file)
        # splitter
        text_splitter = CharacterTextSplitter(
        separator = "\n\n",
        chunk_size = 1000,
        chunk_overlap  = 200,
        )
        all_splits = text_splitter.create_documents([raw_text])

        print("총 " + str(len(all_splits)) + "개의 passage")
        # storage
        vectorstore = FAISS.from_documents(documents=all_splits, embedding=OpenAIEmbeddings())        
        return vectorstore, raw_text
    return None

# generate response using RAG technic
def generate_response(query_text, vectorstore, callback, selected_position=None):

    # 포지션별 검색 쿼리 개선
    if selected_position and selected_position != "전체":
        enhanced_query = f"{selected_position} {query_text}"
    else:
        enhanced_query = query_text
    
    # retriever 
    docs_list = vectorstore.similarity_search(enhanced_query, k=3)
    docs = ""
    for i, doc in enumerate(docs_list):
        docs += f"'문서{i+1}':{doc.page_content}\n"        
    # generator
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0, streaming=True, callbacks=[callback])
    
    # 포지션별 특화 프롬프트
    if selected_position and selected_position != "전체":
        system_content = f"""너는 축구 전술과 규칙을 설명하는 '축구 전술 전문가'야. 특히 {selected_position} 포지션에 특화된 조언을 제공하는 전문가야. 

주어진 축구 규칙서를 참고하여 {selected_position} 포지션의 역할, 기술, 전술에 대해 자세하고 이해하기 쉽게 답변을 해줘. 
{selected_position} 포지션의 특성에 맞는 구체적인 예시와 실전 팁을 포함해서 설명해줘. 
문서에 내용이 정확하게 나와있지 않으면 대답하지 마."""
    else:
        system_content = "너는 축구 전술과 규칙을 설명하는 '축구 전술 전문가'야. 주어진 축구 규칙서를 참고하여 사용자의 질문에 자세하고 이해하기 쉽게 답변을 해줘. 규칙, 전술, 포지션, 기술 등에 대해 구체적인 예시와 함께 설명해줘. 문서에 내용이 정확하게 나와있지 않으면 대답하지 마."
    
    # chaining
    rag_prompt = [
        SystemMessage(content=system_content),
        HumanMessage(
            content=f"질문:{query_text}\n\n{docs}"
        ),
    ]

    response = llm.invoke(rag_prompt)
    return response.content


def generate_summarize(raw_text, callback):
    # generator
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0, streaming=True, callbacks=[callback])
    
    # summarization prompt
    summarize_prompt = [
        SystemMessage(
            content="너는 축구 전술과 규칙을 설명하는 전문가야. 주어진 축구 규칙서의 핵심 내용을 체계적으로 정리해서 요약해줘. 주요 규칙, 포지션별 역할, 기본 전술, 기술 요령 등을 포함해서 학습하기 쉽게 요약해줘."
        ),
        HumanMessage(
            content=f"다음 문서를 요약해줘:\n\n{raw_text}"
        ),
    ]

    response = llm.invoke(summarize_prompt)
    return response.content


# 전술 노트 관련 함수들
def save_to_tactical_notes(question, answer, position=None):
    """전술 노트에 질문과 답변을 저장"""
    if "tactical_notes" not in st.session_state:
        st.session_state["tactical_notes"] = []
    
    note_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "position": position if position and position != "전체" else None,
        "question": question,
        "answer": answer
    }
    st.session_state["tactical_notes"].append(note_entry)


def generate_tactical_notes_txt():
    """전술 노트를 TXT 형식으로 생성"""
    if "tactical_notes" not in st.session_state or not st.session_state["tactical_notes"]:
        return None
    
    notes_content = "⚽ 나만의 축구 전술 노트 ⚽\n"
    notes_content += "=" * 50 + "\n\n"
    notes_content += f"생성일: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    notes_content += f"총 {len(st.session_state['tactical_notes'])}개의 노트\n\n"
    
    for i, note in enumerate(st.session_state["tactical_notes"], 1):
        notes_content += f"📝 노트 {i}\n"
        notes_content += "-" * 30 + "\n"
        notes_content += f"시간: {note['timestamp']}\n"
        if note['position']:
            notes_content += f"포지션: {note['position']}\n"
        notes_content += f"질문: {note['question']}\n"
        notes_content += f"답변: {note['answer']}\n\n"
    
    return notes_content


def generate_tactical_notes_pdf():
    """전술 노트를 PDF 형식으로 생성"""
    if "tactical_notes" not in st.session_state or not st.session_state["tactical_notes"]:
        return None
    
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []
    
    # 제목 스타일
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=18,
        spaceAfter=30,
        alignment=1  # 중앙 정렬
    )
    
    # 헤더 스타일
    header_style = ParagraphStyle(
        'CustomHeader',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=12,
        spaceBefore=12
    )
    
    # 본문 스타일
    body_style = ParagraphStyle(
        'CustomBody',
        parent=styles['Normal'],
        fontSize=10,
        spaceAfter=6
    )
    
    # 제목
    story.append(Paragraph("⚽ 나만의 축구 전술 노트 ⚽", title_style))
    story.append(Spacer(1, 20))
    
    # 메타 정보
    story.append(Paragraph(f"생성일: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", body_style))
    story.append(Paragraph(f"총 {len(st.session_state['tactical_notes'])}개의 노트", body_style))
    story.append(Spacer(1, 20))
    
    # 노트들
    for i, note in enumerate(st.session_state["tactical_notes"], 1):
        story.append(Paragraph(f"📝 노트 {i}", header_style))
        story.append(Paragraph(f"시간: {note['timestamp']}", body_style))
        if note['position']:
            story.append(Paragraph(f"포지션: {note['position']}", body_style))
        story.append(Paragraph(f"질문: {note['question']}", body_style))
        story.append(Paragraph(f"답변: {note['answer']}", body_style))
        story.append(Spacer(1, 12))
    
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# page title
st.set_page_config(page_title='⚽ 축구 전술 분석 챗봇 ⚽', page_icon="⚽", layout="wide")

# 배경색 설정
st.markdown("""
<style>
    .stApp {
        background-color: #f5f5f5;
    }
    .main .block-container {
        background-color: #f5f5f5;
    }
</style>
""", unsafe_allow_html=True)

st.title('⚽ 축구 전술 분석 챗봇 ⚽')
st.markdown("### 📋 축구 경기 규칙과 전술을 배워보세요!")

# file upload
st.markdown("---")
st.markdown("### 📄 축구 규칙서 업로드")
uploaded_file = st.file_uploader('축구 경기 규칙서를 업로드하세요', type=['pdf'], help="축구 경기 규칙, 전술, 포지션 등이 포함된 문서를 업로드해주세요")

# file upload logic
if uploaded_file:
    with st.spinner('축구 규칙서를 분석하고 있습니다...'):
        vectorstore, raw_text = process_uploaded_file(uploaded_file)
        if vectorstore:
            st.session_state['vectorstore'] = vectorstore
            st.session_state['raw_text'] = raw_text
            st.success("✅ 축구 규칙서가 성공적으로 업로드되었습니다!")
            st.info("💡 이제 축구 규칙, 전술, 포지션 등에 대해 질문해보세요!")
        
# 포지션 선택 드롭다운
st.markdown("---")
st.markdown("### 🎯 포지션별 조언")
position_options = ["전체", "골키퍼", "센터백", "풀백", "수비형 미드필더", "중앙 미드필더", "윙어", "스트라이커"]
selected_position = st.selectbox(
    "포지션을 선택하세요 (선택사항):",
    position_options,
    help="특정 포지션에 대한 조언을 받고 싶다면 포지션을 선택하세요"
)

# 전술 노트 섹션
st.markdown("---")
st.markdown("### 📝 나만의 전술 노트")

# 전술 노트 상태 표시
if "tactical_notes" in st.session_state and st.session_state["tactical_notes"]:
    st.info(f"💡 현재 {len(st.session_state['tactical_notes'])}개의 전술 노트가 저장되어 있습니다.")
    
    # 노트 미리보기
    with st.expander("📋 저장된 노트 미리보기", expanded=False):
        for i, note in enumerate(st.session_state["tactical_notes"][-3:], 1):  # 최근 3개만 표시
            st.write(f"**노트 {len(st.session_state['tactical_notes']) - 3 + i}**")
            st.write(f"⏰ {note['timestamp']}")
            if note['position']:
                st.write(f"🎯 포지션: {note['position']}")
            st.write(f"❓ {note['question']}")
            st.write(f"💡 {note['answer'][:100]}...")
            st.markdown("---")
else:
    st.info("💡 아직 저장된 전술 노트가 없습니다. 질문을 하고 답변을 받아보세요!")

# 전술 노트 내보내기 버튼들
col1, col2, col3 = st.columns(3)

with col1:
    if st.button("📄 TXT로 내보내기", disabled=not ("tactical_notes" in st.session_state and st.session_state["tactical_notes"])):
        notes_txt = generate_tactical_notes_txt()
        if notes_txt:
            st.download_button(
                label="📥 전술 노트 다운로드 (TXT)",
                data=notes_txt,
                file_name=f"축구_전술노트_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

with col2:
    if st.button("📑 PDF로 내보내기", disabled=not ("tactical_notes" in st.session_state and st.session_state["tactical_notes"])):
        notes_pdf = generate_tactical_notes_pdf()
        if notes_pdf:
            st.download_button(
                label="📥 전술 노트 다운로드 (PDF)",
                data=notes_pdf,
                file_name=f"축구_전술노트_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                mime="application/pdf"
            )

with col3:
    if st.button("🗑️ 노트 초기화", disabled=not ("tactical_notes" in st.session_state and st.session_state["tactical_notes"])):
        if "tactical_notes" in st.session_state:
            st.session_state["tactical_notes"] = []
            st.success("✅ 전술 노트가 초기화되었습니다!")
            st.rerun()

# chatbot greatings
if "messages" not in st.session_state:
    greeting_content = "안녕하세요! ⚽ 저는 축구 전술과 규칙을 설명해주는 전문가입니다!\n\n📚 **배울 수 있는 내용:**\n• 축구 기본 규칙과 포지션\n• 공격/수비 전술과 빌드업\n• 패스, 드리블, 슈팅, 수비 기술\n• 팀 전술과 포메이션\n\n🎯 **포지션별 조언:**\n• 골키퍼: 빌드업, 위치 선정, 1:1 대응\n• 센터백/풀백: 수비 라인, 커버, 오버래핑 타이밍\n• 미드필더: 압박 회피, 전환, 패스 선택\n• 윙어/스트라이커: 침투, 연계, 결정력\n\n궁금한 축구 전술이나 규칙이 있으시면 언제든 물어보세요! 🎯"
    
    st.session_state["messages"] = [
        ChatMessage(role="assistant", content=greeting_content)
    ]

# conversation history print 
st.markdown("---")
st.markdown("### 💬 축구 전술 상담")
for msg in st.session_state.messages:
    st.chat_message(msg.role).write(msg.content)
    
# message interaction
chat_input_placeholder = "축구 규칙이나 전술에 대해 질문해보세요! (예: '오프사이드 규칙은?', '4-3-3 빌드업 원리는?')"
if selected_position and selected_position != "전체":
    chat_input_placeholder = f"[{selected_position}] 포지션에 대한 질문을 해보세요! (예: '포지셔닝 팁은?', '상황별 판단 기준은?')"

if prompt := st.chat_input(chat_input_placeholder):
    # 포지션 정보를 포함한 사용자 메시지
    if selected_position and selected_position != "전체":
        user_message = f"[{selected_position} 포지션] {prompt}"
    else:
        user_message = prompt
    
    st.session_state.messages.append(ChatMessage(role="user", content=user_message))
    st.chat_message("user").write(user_message)

    with st.chat_message("assistant"):
        stream_handler = StreamHandler(st.empty())
        
        if prompt == "요약":
            response = generate_summarize(st.session_state['raw_text'],stream_handler)
            st.session_state["messages"].append(
                ChatMessage(role="assistant", content=response)
            )
        
        else:
            response = generate_response(prompt, st.session_state['vectorstore'], stream_handler, selected_position)
            st.session_state["messages"].append(
                ChatMessage(role="assistant", content=response)
            )
            
            # 전술 노트에 저장
            save_to_tactical_notes(prompt, response, selected_position)
            st.success("✅ 답변이 전술 노트에 저장되었습니다!")