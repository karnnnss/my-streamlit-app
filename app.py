
import os
import pandas as pd
import streamlit as st
from google import genai
from google.genai import types
import json

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Thai:wght@400;600;700&family=PT+Mono&display=swap');

    @font-face {
        font-family: 'MixedThaiEng';
        src: local('PT Mono');
        unicode-range: U+0000-024F, U+2000-206F, U+20A0-20CF, U+FEFF, U+FFFD;
    }

    @font-face {
        font-family: 'MixedThaiEng';
        src: local('IBM Plex Sans Thai');
        unicode-range: U+0E00-0E7F, U+200C-200D, U+25CC;
    }

    html, body, [class*="css"], .stMarkdown, p, span, div {
        font-family: 'MixedThaiEng', 'IBM Plex Sans Thai', 'PT Mono', sans-serif;
        color: #3C2229;
    }

    html, body, [class*="css"], .stMarkdown, p, span, div, input, textarea, button {
        font-family: 'MixedThaiEng', 'IBM Plex Sans Thai', 'PT Mono', sans-serif !important;
    }

    .stApp {
        background-color: #F2E6D8 !important;
    }

  /* ปุ่มทั้งหมด (รวมปุ่มทรงแคปซูลและปุ่มในฟอร์ม) */
    button,
    [data-testid="stButton"] button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"],
    .stButton > button {
        background-color: #fff8bf !important;
        color: #4E2F1B !important;
        border: 1.5px solid #4E2F1B !important;
    }

    button:hover,
    [data-testid="stButton"] button:hover,
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stBaseButton-primary"]:hover,
    .stButton > button:hover {
        background-color: #ffdee5 !important;
        color: #fff8bf !important;
        border-color: #4E2F1B !important;
    }

    /* เพิ่มขนาดปุ่ม Pills สำหรับเลือกหน้าหลัก */
    div[data-testid="stPills"] button {
        min-height: 3.25rem !important;
        padding: 0.7rem 1.35rem !important;
        font-size: 1.15rem !important;
    }

    /* ช่องพิมพ์ (text_input / text_area) และกรอบนอกตอนโฟกัส */
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    .stTextInput input,
    .stTextArea textarea {
        color: #4E2F1B !important;
        border: 1.5px solid #4E2F1B !important;
    }

    [data-testid="stTextInput"] > div > div,
    [data-testid="stTextInput"] > div > div:focus-within,
    [data-testid="stTextArea"] > div > div,
    [data-testid="stTextArea"] > div > div:focus-within {
        border-color: #FEF08A !important;
    }

    /* ปุ่มตัวเลือก Radio */
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] span,
    .stRadio label,
    .stRadio span {
        color: #FEF08A !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

st.set_page_config(page_title="Allergy Guide",
                   layout="centered",)
st.title("""🍞🥚 A Very First Allergy Guide""")
st.markdown("#ธันยกานต์ สันติวิภานนท์ 6940114822")
st.subheader("🧑🏻‍🌾 About this app")
st.markdown("""ในช่วงเริ่มตรวจพบการแพ้อาหาร ผู้ปกครองหรือผู้แพ้อาจยังไม่แน่ใจเกี่ยวกับความปลอดภัยของอาหารที่จะทาน
            แอพพลิเคชันนี้ทำสำหรับผู้ปกครองมือใหม่ของเด็ก ๆ ที่ตรวจพบการแพ้อาหารหรือบุคคลทั่วไปที่เพิ่งเริ่มตรวจพบการแพ้อาหาร
            และต้องการตรวจสอบว่าอาหารที่ต้องการทานนั้นปลอดภัยไหม โดยเรามีวิธีตรวจสอบ 2 รูปแบบ คือ
            ตรวจสอบจากฐานข้อมูลเมนูอาหารที่เรามีอยู่และการถ่ายฉลากสินค้าอาหารเพื่อให้เราช่วยอ่านส่วนประกอบ
         """)


API_KEY = st.secrets["GEMINI_API_KEY"]
MODEL = "gemini-3.5-flash-lite"

@st.cache_resource
def get_genai_client(api_key):
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

#dataframe download มาจาก https://www.kaggle.com/datasets/uom190346a/food-ingredients-and-allergens?resource=download
@st.cache_data
def load_food_data(csv_path, file_mtime):
    df = pd.read_csv(csv_path)
    # แยกค่าในคอลัมน์ Allergens ออกเป็นแถวละหนึ่งสารก่อภูมิแพ้
    df_explode = (
        df.assign(Allergen=df["Allergens"].astype(str).str.split(","))
        .explode("Allergen")
        .copy()
    )

    df_explode["Food Product"] = df_explode["Food Product"].astype(str).str.strip()
    df_explode["Allergen"] = df_explode["Allergen"].astype(str).str.strip()

    df_explode = df_explode[
        df_explode["Food Product"].notna()
        & (df_explode["Food Product"] != "")
        & (df_explode["Food Product"].str.lower() != "nan")
        & df_explode["Allergen"].notna()
        & (df_explode["Allergen"] != "")
        & (df_explode["Allergen"].str.lower() != "nan")
    ]

    # ตัวอย่าง 3 แถวที่ชื่ออาหารและสารก่อภูมิแพ้ไม่ซ้ำกัน
    seen_foods = set()
    seen_allergens = set()
    picked_rows = []

    for _, row in df_explode[["Food Product", "Allergen"]].iterrows():
        food = row["Food Product"]
        allergen = row["Allergen"]

        if food not in seen_foods and allergen not in seen_allergens:
            seen_foods.add(food)
            seen_allergens.add(allergen)
            picked_rows.append({"Food Product": food, "Allergen": allergen})

        if len(picked_rows) == 3:
            break

    return df_explode, pd.DataFrame(picked_rows)


client = get_genai_client(API_KEY)
DATA_FILE = "food_ingredients_and_allergens.csv"
df_explode, sample_df = load_food_data(DATA_FILE, os.path.getmtime(DATA_FILE))

st.subheader("เลือกวิธีที่ต้องการใช้")
page_choice = st.pills(
    "เลือกวิธีที่ต้องการใช้",
    ["🫒 ตรวจสอบด้วยเมนูอาหาร", "📃 ตรวจสอบด้วยฉลากสินค้า"],
    selection_mode="single",
    label_visibility="collapsed",
    key="allergy_page_choice",
)

if page_choice == "🫒 ตรวจสอบด้วยเมนูอาหาร":
    st.divider()
    st.subheader("🫒 ตรวจสอบด้วยเมนูอาหาร")
    st.markdown("**ตัวอย่างข้อมูลอาหารและสารก่อภูมิแพ้ที่เรามี**")
    st.dataframe(sample_df, use_container_width=True)

    user_input = st.text_input("**บอกประเภท \"อาหารที่แพ้\" และ \"อาหารที่ต้องการตรวจสอบ\" 🍪**",
                               placeholder="ตัวอย่าง: ชั้นแพ้ถั่ว อยากกินไก่สะเต๊ะ กินได้ไหม")

    if st.button("กรอกเรียบร้อยแล้ว"):
        if not user_input:
            st.warning("กรุณากรอกข้อมูลก่อนกดปุ่ม")
        else:
            known_allergens = sorted(df_explode["Allergen"].unique().tolist())
            known_foods = sorted(df_explode["Food Product"].unique().tolist())
            #แปล input ภาษาไทยเป็นภาษาอังกฤษให้หาใน df ได้
            with st.spinner("🫘รอสักครู่..."):
                try:
                    kw = json.loads(
                        client.models.generate_content(
                            model=MODEL,
                            contents=f"""
                                แยก "สิ่งที่แพ้" และ "อาหารที่จะทาน" จากข้อความ: "{user_input.strip()}"
                                แล้วแปลเป็นคำค้นภาษาอังกฤษสำหรับใช้ค้นหาในฐานข้อมูล

                                รายการ Allergen ที่มีในฐานข้อมูล: {known_allergens}
                                รายการ Food Product ที่มีในฐานข้อมูล: {known_foods}

                                กติกาการแปล:
                                - หากสิ่งที่แพ้เกี่ยวข้องกับสารก่อภูมิแพ้ แต่ไม่ใช่ชื่อที่ตรงกัน เช่น
                                นม / นมวัว / ผลิตภัณฑ์จากนม ให้รวมคำว่า "Dairy" (และคำที่ตรงกับรายการ Allergen ในฐานข้อมูล) มาด้วยเสมอ
                                ทำกับทุก ๆ สารก่อภูมิแพ้ที่เกี่ยวข้องกับสิ่งที่แพ้
                                - พยายามเลือกคำให้ตรงหรือใกล้เคียงกับคำที่มีอยู่ในรายการข้างต้นมากที่สุด เพื่อให้ค้นหาในตารางเจอ

                        ตอบเป็น JSON เท่านั้น:
                        {{"allergy_en": [], "food_en": []}}
                                """,
                            config={"response_mime_type": "application/json"},
                        ).text
                    )
        
                    allergy_kws = [k.lower().strip() for k in kw.get("allergy_en", []) if k]
                    food_kws = [k.lower().strip() for k in kw.get("food_en", []) if k]
        
            #กรองใน df_explode
                    found_df = df_explode[
                        df_explode["Food Product"]
                        .str.lower()
                        .apply(lambda x: any(k in x for k in food_kws))
                    ].drop_duplicates()
                    risky_df = found_df[
                        found_df["Allergen"]
                        .str.lower()
                        .apply(lambda x: any(k in x for k in allergy_kws))
                    ].drop_duplicates()
        
            #ให้ Gemini สรุปจากแถวที่เจอ
                    ans = client.models.generate_content(
                        model=MODEL,
                        contents=f"""
                            ข้อมูลที่พบของอาหาร: {found_df.to_dict(orient="records")}
                            ข้อมูลที่ตรงกับสารก่อภูมิแพ้: {risky_df.to_dict(orient="records")}
                            ตอบเฉพาะข้อความเดียวตามเงื่อนไขนี้เท่านั้น:
                            - ถ้ามีสารก่อภูมิแพ้ที่แพ้: ควรหลีกเลี่ยง \"(ชื่ออาหารภาษาไทย)\" มีส่วนผสมของ \"(ชื่อสารก่อภูมิแพ้ภาษาไทย) "
                            - ถ้าพบอาหารแต่ไม่มีสารก่อภูมิแพ้ที่แพ้: สามารถทานได้ อาหารที่ต้องการทานไม่มีส่วนผสมของอาหารที่แพ้
                            - ถ้าไม่พบอาหาร: ไม่พบข้อมูลของอาหารนี้ในฐานข้อมูลของเรา เรากำลังพัฒนาฐานข้อมูลให้ครอบคลุมมากขึ้นในอนาคต
                            """,
                    )

                    text = ans.text.strip()

                    if "ควรหลีกเลี่ยง" in text:
                        st.markdown(
                            f':red-badge[❗] <span style="font-size: 1.25rem; color: #790C12; font-weight: 600;">{text}</span>',
                            unsafe_allow_html=True,
                        )
                    elif "สามารถทานได้" in text:
                        st.markdown(
                            f':green-badge[✅] <span style="font-size: 1.25rem; color: #526531; font-weight: 600;">{text}</span>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            f':gray-badge[ℹ️] <span style="font-size: 1.25rem; color: #4F494B; font-weight: 600;">{text}</span>',
                            unsafe_allow_html=True,
                        )    
                    
                    if not found_df.empty:
                        st.caption("ข้อมูลที่พบจากฐานข้อมูลของเรา:")
                        output_df = found_df.drop(columns=["Sweetener", "Allergens", "Prediction"])
                        output_columns = list(output_df.columns)
                        if "Food Product" in output_columns and "Allergen" in output_columns:
                            output_columns.remove("Allergen")
                            food_index = output_columns.index("Food Product")
                            output_columns.insert(food_index + 1, "Allergen")
                            output_df = output_df[output_columns]
                        st.dataframe(output_df, use_container_width=True)
                        st.caption("ข้อมูลอาจมีข้อผิดพลาด หากไม่มั่นใจโปรดตรวจสอบกับร้านอาหารที่ทานอีกครั้ง ")
                    
                except Exception as e:
                    st.error(f"เกิดข้อผิดพลาด: {e}")
                    
                    

if page_choice == "📃 ตรวจสอบด้วยฉลากสินค้า":
    st.divider()
    st.subheader("📃 ตรวจสอบด้วยฉลากสินค้า")
    label_allergy = st.text_input("**บอกประเภทอาหารที่แพ้🍤**", key="label_allergy", placeholder="เช่น แป้งสาลี")
    
    image_method = st.radio(
        "เลือกรูปแบบ (สามารถใช้ฉลากได้ทุกภาษา)",
        ["ถ่ายรูปฉลาก", "อัปโหลดรูปฉลาก"],
        index=1,
        horizontal=True,
        key="label_image_method",
    )
    if image_method == "ถ่ายรูปฉลาก":
        label_image = st.camera_input("ถ่ายรูป", key="label_camera")
    else:
        label_image = st.file_uploader(
            "เลือกรูปจากเครื่อง", type=["jpg", "jpeg", "png", "webp"], key="label_upload"
        )
    if label_image is not None:
        st.image(label_image, caption="รูปฉลากของคุณ", use_container_width=True)

    if st.button("เรียบร้อย", key="check_label"):
        if not label_allergy.strip():
            st.warning("กรุณาระบุอาหารที่แพ้")
        elif label_image is None:
            st.warning("กรุณาถ่ายรูปหรืออัปโหลดรูป")
        else:
            with st.spinner("🫘รอสักครู่..."):
                try:
                    image_part = types.Part.from_bytes(
                        data=label_image.getvalue(),
                        mime_type=label_image.type or "image/jpeg",
                    )
                    label_result = json.loads(client.models.generate_content(
                        model=MODEL,
                        contents=[f"""อ่านฉลากอาหารในภาพ โดยผู้ใช้ต้องการตรวจสอบการแพ้: {label_allergy.strip()} ถ้ามีคำอื่น ๆ มาด้วย ให้ตัดเลือกมาแค่ชื่ออาหารที่ผู้ใช้แพ้
                                    ตอบเป็น JSON ภาษาไทยเท่านั้น ตามรูปแบบ:
                                    {{"ingredients":[{{"name":"ชื่อส่วนผสมแปลเป็นภาษาไทย (คำต้นฉบับ)", "percentage":null}}], "match":"พบ|ไม่พบในข้อความที่อ่านได้|อ่านฉลากไม่ชัด", "location":"ตำแหน่งที่พบเป็นภาษาไทย", "label_text":"ข้อความที่พบแปลเป็นภาษาไทย (คำต้นฉบับบนฉลาก)", "percentage":null}}
                                    กติกา:
                                    - ตอบเป็นภาษาไทยทั้งหมด รวมถึงชื่อส่วนผสมและตำแหน่ง; ถ้าฉลากเป็นภาษาอื่น ให้แปลเป็นไทยและใส่คำต้นฉบับในวงเล็บ
                                    - ดึงส่วนผสมทั้งหมดที่อ่านได้จากฉลาก ใส่แต่ละรายการแยกกันใน ingredients โดยแยกชื่อภาษาไทยไว้ใน name และเปอร์เซ็นต์ไว้ใน percentage; ไม่กรองตามสารที่ผู้ใช้แพ้
                                    - ระบุเปอร์เซ็นต์ของส่วนผสมเฉพาะเมื่อฉลากพิมพ์ไว้โดยตรง ถ้าไม่มีให้เป็น null ห้ามประมาณ
                                    - ถ้าอ่านรายการส่วนผสมไม่ได้ ให้ ingredients เป็น []
                                    - ตรวจชื่อสารที่ผู้ใช้ระบุ รวมถึงชื่อที่เกี่ยวข้องที่เห็นได้ชัด
                                    - ถ้าพบ ให้บอกตำแหน่งในช่อง location และคัดข้อความจริงบนฉลากที่ทำให้พบลงช่อง label_text; 
                                    - ถ้าไม่พบคำที่เกี่ยวข้องในข้อความที่อ่านได้ ให้ใช้ match ว่า ไม่พบในข้อความที่อ่านได้
                                    - ถ้าภาพหรือข้อความไม่ชัด/ไม่ครบ ให้ใช้ match ว่า อ่านฉลากไม่ชัด ห้ามสรุปว่าไม่พบ""", image_part],
                        config={"response_mime_type": "application/json"},
                    ).text)
                    match = label_result.get("match", "อ่านฉลากไม่ชัด")
                    ingredients = label_result.get("ingredients", [])
                    if isinstance(ingredients, str):
                        ingredients = [{"name": item.strip(), "percentage": None} for item in ingredients.split(",") if item.strip()]
                    if match == "พบ":
                        result_text = "พบส่วนผสม/ข้อมูลที่เกี่ยวข้องกับอาหารที่แพ้ในฉลาก"
                        location = label_result.get("location") or ""
                        label_text = label_result.get("label_text") or ""
                        if location:
                            result_text += f" ที่{location}"
                        if label_text:
                            result_text += f" ระบุว่า{label_text}"
                        st.error(result_text)
                    elif match == "ไม่พบในข้อความที่อ่านได้":
                        st.success("ไม่พบส่วนประกอบ/ข้อมูลที่เกี่ยวข้องกับอาหารที่แพ้ในฉลาก เพื่อความปลอดภัยโปรดตรวจสอบด้วยตนเองอีกครั้ง")
                    else:
                        st.warning("ฉลากไม่ชัดเจน ไม่สามารถอ่านได้")
                    if ingredients:
                        ingredient_rows = []
                        for item in ingredients:
                            if isinstance(item, dict):
                                ingredient_rows.append({
                                    "Ingredients": str(item.get("name", "")).strip(),
                                    "%": item.get("percentage") if item.get("percentage") is not None else "ไม่ระบุ",
                                })
                            else:
                                ingredient_rows.append({"Ingredients": str(item).strip(), "": "ไม่ระบุ"})
                        ingredients_df = pd.DataFrame(ingredient_rows)
                        ingredients_df = ingredients_df[ingredients_df["Ingredients"] != ""].drop_duplicates().reset_index(drop=True)
                        st.markdown("**ส่วนประกอบที่อ่านได้จากฉลาก**")
                        st.dataframe(ingredients_df, hide_index=True, use_container_width=True)
                    else:
                        st.markdown("ไม่มีส่วนประกอบและปริมาณระบุในฉลาก")
                    st.caption("เครื่องมือนี้สร้างขึ้นเพื่ออำนวยความสะดวกเท่านั้น ข้อมูลอาจมีข้อผิดพลาด หากไม่มั่นใจโปรดตรวจสอบด้วยตนเองอีกครั้ง")
                except Exception as e:
                    st.error(f"อ่านฉลากไม่สำเร็จ: {e}")
