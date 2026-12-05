import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
import io
import os

import edge_tts
from gtts import gTTS
from google import genai
from google.genai import types
import streamlit as st
import streamlit.components.v1 as components

# 1. 페이지 설정
st.set_page_config(page_title="AI 해설 by Kevin", page_icon="🎄")
st.title("🎄 AI 해설 by Kevin")


# 2. Gemini API 키 안전 로드 (Secrets, 환경변수, 사이드바 순)
def load_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return st.secrets["GEMINI_API_KEY"]
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY") or st.sidebar.text_input(
        "Gemini API Key 입력", type="password"
    )


api_key = load_api_key()

voice_option = st.sidebar.selectbox(
    "AI 성우 목소리 선택",
    options=[
        ("차분한 여성 목소리 (선희)", "ko-KR-SunHiNeural"),
        ("부드러운 남성 목소리 (인준)", "ko-KR-InJoonNeural"),
    ],
    format_func=lambda x: x[0],
)
selected_voice = voice_option[1]

if not api_key:
    st.warning("왼쪽 사이드바에 Gemini API Key를 입력해 주세요.")
    st.stop()

client = genai.Client(api_key=api_key)


# edge-tts 메모리 기반 음성 생성
async def _generate_edge_tts_bytes(text: str, voice: str) -> bytes:
    communicate = edge_tts.Communicate(text, voice)
    fp = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            fp.write(chunk["data"])
    return fp.getvalue()


def _run_async(coro):
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(asyncio.run, coro).result()


# MP3 바이트와 사용된 엔진 이름을 반환
def text_to_speech(text: str, voice: str) -> tuple[bytes, str]:
    clean_text = text.replace("*", "").replace("#", "").strip()
    if not clean_text:
        return b"", "빈 텍스트"

    edge_err = None
    try:
        audio_bytes = _run_async(_generate_edge_tts_bytes(clean_text, voice))
        if len(audio_bytes) > 0:
            return audio_bytes, "edge-tts"
        edge_err = "빈 오디오 응답"
    except Exception as e:
        edge_err = str(e)

    # edge-tts 실패 시 gTTS로 자동 전환
    try:
        fp = io.BytesIO()
        tts = gTTS(text=clean_text, lang="ko")
        tts.write_to_fp(fp)
        audio_bytes = fp.getvalue()
        if len(audio_bytes) > 0:
            return audio_bytes, "gTTS (자동 전환)"
        return b"", f"gTTS 빈 오디오 (edge-tts 오류: {edge_err})"
    except Exception as gtts_err:
        return b"", f"edge-tts 오류: {edge_err} / gTTS 오류: {gtts_err}"


# HTML 오디오 플레이어 전용 렌더링
def render_html_audio_player(
    audio_bytes: bytes, engine_info: str, filename: str, key: str
):
    size_kb = len(audio_bytes) / 1024
    st.caption(f"🔊 음성 엔진: {engine_info} | 크기: {size_kb:.1f} KB")

    b64_audio = base64.b64encode(audio_bytes).decode("utf-8")
    html_code = f"""
    <html>
      <body style="margin:0; padding:0; background:transparent;">
        <audio controls preload="auto" style="width:100%; height:48px;">
          <source src="data:audio/mpeg;base64,{b64_audio}" type="audio/mpeg">
          브라우저가 MP3 재생을 지원하지 않습니다.
        </audio>
      </body>
    </html>
    """
    components.html(html_code, height=56)

    st.download_button(
        label="⬇️ MP3 파일로 내려받기",
        data=audio_bytes,
        file_name=filename,
        mime="audio/mpeg",
        key=key,
    )


# 업로드 파일 변환 및 내용 검증용 정보 반환
def build_file_part(uploaded_file):
    file_bytes = uploaded_file.getvalue()
    filename = (uploaded_file.name or "").lower()

    if len(file_bytes) == 0:
        return None, "빈 파일입니다.", True

    if filename.endswith(".pdf") or uploaded_file.type == "application/pdf":
        file_part = types.Part.from_bytes(data=file_bytes, mime_type="application/pdf")
        preview = (
            f"PDF 파일 확인됨: `{uploaded_file.name}` ({len(file_bytes) / 1024:.1f} KB)\n\n"
            "PDF 원문 데이터가 Gemini로 직접 전달됩니다."
        )
        return file_part, preview, False

    decoded_text = None
    used_encoding = "utf-8"
    for encoding in ("utf-8-sig", "utf-8", "cp949", "euc-kr"):
        try:
            decoded_text = file_bytes.decode(encoding)
            used_encoding = encoding
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        decoded_text = file_bytes.decode("utf-8", errors="ignore")
        used_encoding = "utf-8 (일부 문자 무시)"

    stripped = decoded_text.strip()
    if not stripped:
        return None, "텍스트 내용이 비어 있습니다.", True

    snippet = stripped[:500] + ("..." if len(stripped) > 500 else "")
    preview = (
        f"TXT 파일 확인됨: `{uploaded_file.name}` "
        f"(총 {len(stripped):,}자, 인코딩: {used_encoding})\n\n"
        f"--- 읽은 내용 미리보기 ---\n{snippet}"
    )
    return stripped, preview, False


# 세션 상태 초기화
def reset_session():
    st.session_state.file_text = ""
    st.session_state.explanation_audio = b""
    st.session_state.explanation_engine = ""
    st.session_state.answer_text = ""
    st.session_state.answer_audio = b""
    st.session_state.answer_engine = ""


for key, default in (
    ("uploaded_file_id", None),
    ("file_text", ""),
    ("explanation_audio", b""),
    ("explanation_engine", ""),
    ("answer_text", ""),
    ("answer_audio", b""),
    ("answer_engine", ""),
):
    if key not in st.session_state:
        st.session_state[key] = default

# 3. 성경 구절 파일 업로드 (TXT 또는 PDF)
uploaded_file = st.file_uploader(
    "해설 파일을 업로드하세요 (TXT, PDF)", type=["txt", "pdf"]
)

file_part = None
is_empty_file = True

if uploaded_file is not None:
    # 새 파일로 바뀌면 기존 요약·음성·답변 초기화
    current_file_id = (uploaded_file.name, uploaded_file.size)
    if st.session_state.uploaded_file_id != current_file_id:
        st.session_state.uploaded_file_id = current_file_id
        reset_session()

    file_part, file_preview, is_empty_file = build_file_part(uploaded_file)

    with st.expander("📄 업로드된 파일 읽기 확인", expanded=False):
        if is_empty_file:
            st.error(file_preview)
        else:
            st.text(file_preview)

    # 4. 버튼 클릭 시 성경 구절 설명 생성
    if st.button("📖 내용 설명 시작하기", use_container_width=True):
        if is_empty_file or file_part is None:
            st.error("업로드된 파일에 읽을 수 있는 내용이 없습니다. 다른 파일을 올려 주세요.")
        else:
            with st.spinner("AI가 업로드한 내용을 읽고 설명을 준비하고 있습니다..."):
                try:
                    prompt = (
                        "반드시 첨부된 파일 안에 들어 있는 용만 근거로 삼아, "
                        "따뜻하고 다정한 구어체 설명을 "
                        "4~5문장으로 작성해 줘. 파일 속 실제 핵심 내용을 자연스럽게 "
                        "언급하고, 파일에 없는 구절은 임의로 지어내지 마. "
                        "읽기 자연스럽게 특수기호나 마크다운(*, # 등)은 절대 쓰지 마."
                    )
                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=[file_part, prompt],
                    )
                    explanation = (response.text or "").strip()
                    st.session_state.file_text = explanation

                    audio_bytes, engine_info = text_to_speech(
                        explanation, selected_voice
                    )
                    st.session_state.explanation_audio = audio_bytes
                    st.session_state.explanation_engine = engine_info

                    if not audio_bytes:
                        st.error(f"음성 파일 생성에 실패했습니다. ({engine_info})")
                except Exception as e:
                    st.error(f"설명 생성 중 오류가 발생했습니다: {e}")

# 저장된 설명 및 HTML 오디오 플레이어 표시
if st.session_state.file_text:
    st.success("설명 준비 완료!")
    st.write(st.session_state.file_text)

if st.session_state.explanation_audio:
    render_html_audio_player(
        st.session_state.explanation_audio,
        st.session_state.explanation_engine,
        "bible_explanation.mp3",
        key="download_explanation",
    )

st.divider()

# 5. 설명이 끝난 후 질문하기 ("마니또는 어때?")
st.subheader("🎤 질문하기 (예: '내용중 에서 질문")
audio_question = st.audio_input("마이크 버튼을 누르고 질문한 뒤 정지 버튼을 누르세요")

if audio_question is not None:
    if uploaded_file is None or file_part is None:
        st.warning("먼저 위에서 성경 구절 파일을 올려 주세요.")
    elif not st.session_state.file_text:
        st.warning("먼저 '📖 내용 설명 시작하기' 버튼을 실행해 주세요.")
    else:
        if st.button("💬 질문 답변 듣기", use_container_width=True):
            with st.spinner("질문을 듣고 답변을 준비 중입니다..."):
                try:
                    question_bytes = audio_question.getvalue()
                    audio_mime = audio_question.type or "audio/wav"
                    qa_prompt = (
                        f"앞서 설명한 구절 요약: [{st.session_state.file_text}]\n"
                        "첨부된 원본  파일과 위 요약을 참고하고, 사용자가 녹음한 음성 질문을 들은 뒤 "
                        "구절의 메시지를 연결해서  따뜻한 답변을 "
                        "3문장 이내의 구어체로 해 줘. 특수기호나 마크다운은 절대 사용하지 마."
                    )
                    qa_response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=[
                            file_part,
                            types.Part.from_bytes(
                                data=question_bytes, mime_type=audio_mime
                            ),
                            qa_prompt,
                        ],
                    )
                    answer_text = (qa_response.text or "").strip()
                    st.session_state.answer_text = answer_text

                    ans_audio, ans_engine = text_to_speech(answer_text, selected_voice)
                    st.session_state.answer_audio = ans_audio
                    st.session_state.answer_engine = ans_engine

                    if not ans_audio:
                        st.error(f"답변 음성 생성에 실패했습니다. ({ans_engine})")
                except Exception as e:
                    st.error(f"질문 답변 생성 중 오류가 발생했습니다: {e}")

if st.session_state.answer_text:
    st.info(f"💬 AI 답변: {st.session_state.answer_text}")

if st.session_state.answer_audio:
    render_html_audio_player(
        st.session_state.answer_audio,
        st.session_state.answer_engine,
        "manito_answer.mp3",
        key="download_answer",
    )