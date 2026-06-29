import streamlit as st
import os
import cv2
from ultralytics import YOLO
from openai import OpenAI
import tempfile
from moviepy import VideoFileClip
import pandas as pd # Nowy import do wykresów!

# ==========================================
# KONFIGURACJA
# ==========================================

FREE_MODELS = {
    "GLM-4 5-air": "z-ai/glm-4.5-air:free",
    "Baidu": "baidu/cobuddy:free"
}

AI_PERSONAS = {
    "🏟️ Komentator sportowy": "Jesteś ekstatycznym komentatorem sportowym. Komentujesz to nagranie jak finał mistrzostw świata!",
    "🚨 Przerażony strażnik": "Jesteś przerażonym, panikującym strażnikiem podwórka. Lis to Twoje największe koszmarne widmo!",
    "🇬🇧 Brytyjski narrator (David Attenborough)": "Jesteś wybitnym brytyjskim narratorem filmów przyrodniczych. Mówisz z dystyngowanym, spokojnym humorem o dramacie natury na podwórku.",
    "🤡 Śmieszny sąsiad": "Jesteś wścibskim, wiejskim sąsiadem, który plotkuje o cudzych kurach z dużą dozą sarkazmu."
}

client = None

@st.cache_resource
def load_yolo_model():
    return YOLO('best.pt')

yolo_model = load_yolo_model()

# ==========================================
# FUNKCJE POMOCNICZE
# ==========================================

def convert_for_streamlit(input_path):
    """Konwertuje wideo z YOLO na H.264 dla przeglądarki"""
    try:
        output_path = input_path.replace('.avi', '_web.mp4').replace('.mp4', '_web.mp4')
        clip = VideoFileClip(input_path)
        clip.write_videofile(output_path, codec='libx264', audio_codec='aac', logger=None)
        clip.close()
        return output_path
    except Exception as e:
        st.warning(f"Nie udało się przekonwertować wideo: {e}")
        return input_path

def process_video(video_path, conf_val, iou_val):
    """Przetwarza wideo, zbiera statystyki i tworzy historię dla wykresu"""
    max_chickens = 0
    max_foxes = 0
    total_chickens = 0
    total_foxes = 0
    frames_processed = 0
    
    # Listy do wykresu
    chicken_history = []
    fox_history = []
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_video_frames / fps if fps > 0 else 0
    cap.release()
    
    progress_bar = st.progress(0, text="Rozpoznawanie obiektów na wideo...")
    
    results_generator = yolo_model.predict(
        video_path, 
        conf=conf_val, 
        iou=iou_val, 
        stream=True, 
        save=True, 
        vid_stride=2, 
        verbose=False
    )
    
    for results in results_generator:
        frames_processed += 1
        
        if frames_processed % 10 == 0:
            progress_bar.progress(min(frames_processed / (total_video_frames/2), 0.99), text=f"Przetwarzam klatkę {frames_processed*2}...")
            
        current_chickens = 0
        current_foxes = 0
        for box in results.boxes:
            cls_id = int(box.cls[0])
            class_name = yolo_model.names[cls_id]
            if class_name == 'Kura':
                current_chickens += 1
            elif class_name == 'Lis':
                current_foxes += 1
                
        max_chickens = max(max_chickens, current_chickens)
        max_foxes = max(max_foxes, current_foxes)
        total_chickens += current_chickens
        total_foxes += current_foxes
        
        # Zapisz historię co 5 przeanalizowaną klatkę (żeby nie zapchać pamięci)
        if frames_processed % 5 == 0:
            # Obliczamy czas w sekundach dla osi X (frames_processed * 2, bo vid_stride=2)
            time_sec = (frames_processed * 2) / fps if fps > 0 else frames_processed
            chicken_history.append({'Czas (s)': time_sec, 'Ilość': current_chickens, 'Zwierzę': 'Kura'})
            fox_history.append({'Czas (s)': time_sec, 'Ilość': current_foxes, 'Zwierzę': 'Lis'})
        
    progress_bar.progress(1.0, text="Zakończono analizę YOLO! Konwertuję wideo...")
    
    avg_chickens = total_chickens / frames_processed if frames_processed > 0 else 0
    avg_foxes = total_foxes / frames_processed if frames_processed > 0 else 0
    
    predict_dir = 'runs/detect'
    predict_folders = [d for d in os.listdir(predict_dir) if d.startswith('predict')]
    predict_folders.sort(key=lambda x: os.path.getmtime(os.path.join(predict_dir, x)), reverse=True)
    
    latest_predict_dir = os.path.join(predict_dir, predict_folders[0])
    saved_videos = [os.path.join(latest_predict_dir, f) for f in os.listdir(latest_predict_dir) if f.endswith(('.mp4', '.avi'))]
    
    if saved_videos:
        raw_video_path = saved_videos[0]
        web_friendly_path = convert_for_streamlit(raw_video_path)
        chart_data = pd.DataFrame(chicken_history + fox_history)
        return web_friendly_path, max_chickens, max_foxes, avg_chickens, avg_foxes, duration, chart_data
    else:
        return None, max_chickens, max_foxes, avg_chickens, avg_foxes, duration, pd.DataFrame()

def get_ai_commentary(chickens, foxes, model_id, api_key, persona_prompt):
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    
    prompt = f"""
    {persona_prompt}
    Na nagraniu z monitoringu wykryto średnio {chickens} kur oraz {foxes} lisów na jedną klatkę.
    Skomentuj to krótko, humorystycznie i z polskim pazurem. 
    Odpowiedz w maksymalnie 3 zdaniach.
    """

    try:
        completion = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": "Odpowiadasz po polsku."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.9
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"Błąd podczas generowania komentarza: {e}"

# ==========================================
# INTERFEJS UŻYTKOWNIKA (STREAMLIT)
# ==========================================

st.set_page_config(page_title="Kury vs Lisy AI", page_icon="🐔🦊", layout="wide")
st.title("🐔 Kury vs Lisy - Detektor i Komentator AI 🦊")

with st.sidebar:
    st.header("⚙️ Ustawienia")
    
    # Ustawienia API
    openrouter_api_key = st.text_input("Klucz OpenRouter API", type="password", help="Potrzebny tylko do komentarza AI.")
    
    st.markdown("---")
    st.subheader("🎯 Parametry Detekcji (YOLO)")
    
    # Suwaki czułości
    conf_slider = st.slider("Próg Pewności (Confidence)", min_value=0.05, max_value=0.95, value=0.2, step=0.05, 
                            help="Niższa wartość = więcej ramek (większy chaos). Wyższa wartość = tylko pewne detekcje.")
    iou_slider = st.slider("Próg Nakładania (IOU)", min_value=0.1, max_value=0.95, value=0.7, step=0.05,
                           help="Zmniejsz, jeśli model rysuje kilka ramek na jednym obiekcie.")
    
    st.markdown("---")
    st.markdown("Wytrenowany model YOLOv8 działający lokalnie.")

uploaded_file = st.file_uploader("Wybierz plik wideo...", type=['mp4', 'avi', 'mov'])

if uploaded_file is not None:
    if st.session_state.get('current_file_name') != uploaded_file.name:
        st.session_state.current_file_name = uploaded_file.name
        st.session_state.analysis_done = False
        st.session_state.output_video_path = None
        for key in ['num_chickens', 'num_foxes', 'avg_chickens', 'avg_foxes', 'duration', 'chart_data']:
            if key in st.session_state:
                del st.session_state[key]

if uploaded_file is not None:
    tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
    tfile.write(uploaded_file.read())
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Oryginalne wideo")
        st.video(tfile.name)
        
    if st.button("🚀 Analizuj nagranie!", type="primary"):
        with st.spinner("Mózg wizyjny (YOLO) pracuje... To może potrwać chwilę."):
            (output_video_path, 
             st.session_state.num_chickens, 
             st.session_state.num_foxes, 
             st.session_state.avg_chickens, 
             st.session_state.avg_foxes, 
             st.session_state.duration,
             st.session_state.chart_data) = process_video(tfile.name, conf_slider, iou_slider)
            
            st.session_state.output_video_path = output_video_path
            st.session_state.analysis_done = True

    if st.session_state.get('analysis_done'):
        st.markdown("---")
        st.subheader("📊 Zaawansowane statystyki detekcji")
        
        mins = int(st.session_state.duration // 60)
        secs = st.session_state.duration % 60
        
        stat_col1, stat_col2, stat_col3 = st.columns(3)
        
        with stat_col1:
            st.metric("⏱️ Czas trwania", f"{mins:02d}:{secs:05.2f}")     
        with stat_col2:
            st.metric("🐔 Szczytowa liczba kur", st.session_state.num_chickens)
            st.metric("🦊 Szczytowa liczba lisów", st.session_state.num_foxes)
        with stat_col3:
            st.metric("🐔 Średnia kur / klatka", f"{st.session_state.avg_chickens:.2f}")
            st.metric("🦊 Średnia lisów / klatka", f"{st.session_state.avg_foxes:.2f}")
            
        # Sekcja WYKRESU
        st.markdown("### 📈 Aktywność zwierząt w czasie")
        if not st.session_state.chart_data.empty:
            st.line_chart(st.session_state.chart_data, x='Czas (s)', y='Ilość', color='Zwierzę')
        else:
            st.info("Brak danych do wykresu.")
            
        # Sekcja wideo i pobierania
        with col2:
            st.subheader("Wideo z detekcją")
            if st.session_state.output_video_path:
                st.video(st.session_state.output_video_path)
                
                # PRZYCISK POBIERANIA
                with open(st.session_state.output_video_path, 'rb') as f:
                    st.download_button(
                        label="⬇️ Pobierz wideo z detekcją",
                        data=f,
                        file_name=f"detekcja_{uploaded_file.name}",
                        mime='video/mp4'
                    )
            else:
                st.error("Nie udało się wygenerować wideo z detekcją.")
            
        st.markdown("---")
        st.subheader("🤖 Komentarz Sztucznej Inteligencji")
        
        if not openrouter_api_key:
            st.warning("Aby wygenerować komentarz, wpisz klucz OpenRouter API w menu po lewej stronie.")
        else:
            persona_col1, persona_col2 = st.columns(2)
            with persona_col1:
                selected_model_name = st.selectbox("Wybierz model LLM:", options=list(FREE_MODELS.keys()))
                selected_model_id = FREE_MODELS[selected_model_name]
            with persona_col2:
                selected_persona_name = st.selectbox("Wybierz personę AI:", options=list(AI_PERSONAS.keys()))
                selected_persona_prompt = AI_PERSONAS[selected_persona_name]
                
            if st.button("✨ Generuj komentarz z AI"):
                with st.spinner(f"Model {selected_model_name} wciela się w {selected_persona_name}..."):
                    commentary = get_ai_commentary(
                        st.session_state.avg_chickens, 
                        st.session_state.avg_foxes, 
                        selected_model_id,
                        openrouter_api_key,
                        selected_persona_prompt
                    )
                st.info(f"**{selected_persona_name} mówi:**\n\n{commentary}")