"""터미널 질문을 Modal GPU의 LangChain 모델로 전달합니다."""

import modal

# MODEL_ID ← 사용할 Qwen 모델 ID
MODEL_ID = "Qwen/Qwen3-0.6B"
# CACHE_DIR ← 모델 캐시의 원격 컨테이너 경로
CACHE_DIR = "/model-cache"

# app ← Modal에서 사용할 애플리케이션 등록
app = modal.App("ai-example-modal-chat")
# cache ← 모델 파일을 보존할 Modal Volume 열기 또는 생성
cache = modal.Volume.from_name("ai-example-modal-chat-cache", create_if_missing=True)
# image ← Python 3.12 이미지에 라이브러리 설치 및 HF_HOME 캐시 경로 설정
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("torch", "transformers>=5,<6", "langchain-huggingface==1.2.3")
    .env({"HF_HOME": CACHE_DIR})
)


# 원격 실행 설정 ← 사용 가능한 GPU, 컨테이너 이미지, 캐시 볼륨, 실행 제한 600초
@app.cls(image=image, gpu="any", volumes={CACHE_DIR: cache}, timeout=600)
class ChatModel:
    # 컨테이너 시작 시 load를 한 번 실행 (질문마다 모델을 다시 로드하지 않음)
    @modal.enter()
    def load(self) -> None:
        """새 GPU 컨테이너에서 모델을 한 번 로드합니다."""
        from langchain_huggingface import HuggingFacePipeline

        # llm ← 지정 모델 ID의 Hugging Face 텍스트 생성 모델을 GPU 0에 float16으로 로드
        # 생성 설정 ← 최대 새 토큰 256개, 샘플링 활성화 및 temperature/top-p/top-k 지정
        self.llm = HuggingFacePipeline.from_model_id(
            model_id=MODEL_ID,
            task="text-generation",
            device=0,
            model_kwargs={"dtype": "float16"},
            pipeline_kwargs={
                "max_new_tokens": 256,
                "do_sample": True,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
            },
        )
        # 모델 파일 다운로드 결과를 Volume에 커밋하여 다음 컨테이너에서 재사용
        cache.commit()

    # generate를 Modal 원격 호출 가능한 메서드로 등록
    @modal.method()
    def generate(self, prompt: str) -> str:
        """질문을 Qwen 채팅 형식으로 만들고 LangChain으로 답변을 받습니다."""
        # chat_prompt ← 사용자 입력을 Qwen 채팅 템플릿으로 변환
        # 답변 생성 시작 표시는 추가하고 thinking 모드는 끔
        chat_prompt = self.llm.pipeline.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # 반환 ← LLM 응답에서 입력 프롬프트 제외 후 앞뒤 공백 제거
        return self.llm.invoke(chat_prompt, skip_prompt=True).strip()


# main을 로컬 터미널 진입점으로 등록 (GPU 컨테이너에서 실행되지 않음)
@app.local_entrypoint()
def main() -> None:
    """로컬 터미널의 질문을 Modal 원격 메서드에 연결합니다."""
    from modal_chat.cli import run_chat

    # model ← 원격 ChatModel 클래스의 호출용 객체
    model = ChatModel()
    # 질문 반복 처리 ← 입력받을 때마다 원격 generate 메서드에 질문 전달
    run_chat(lambda prompt: model.generate.remote(prompt))
