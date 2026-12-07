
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
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F2E6D8;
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
            และต้องการตรวจสอบว่าอาหารที่ต้องการทานนั้นปลอดภัยไหม โดยเรามีฐานข้อมูลเมนูอาหารอยู่ส่วนหนึ่งเพื่อให้ผู้ใช้พิมพ์ตรวจสอบได้
         """)


API_KEY = st.secrets["GEMINI_API_KEY"]
MODEL = "gemini-3.5-flash-lite"

@st.cache_resource
def get_genai_client(api_key):
    return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])

#dataframe download มาจาก https://www.kaggle.com/datasets/uom190346a/food-ingredients-and-allergens?resource=download
@st.cache_data
def load_food_data(csv_path, file_mtime):
    """โหลดและเตรียมข้อมูลอาหาร โดย cache ผลลัพธ์ไว้จนกว่าไฟล์จะเปลี่ยน"""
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

    # คัดตัวอย่าง 3 แถวที่ชื่ออาหารและสารก่อภูมิแพ้ไม่ซ้ำกัน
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

st.markdown("**ตัวอย่างข้อมูลอาหารและสารก่อภูมิแพ้ที่เรามี**")
st.dataframe(sample_df, use_container_width=True)

st.divider()

st.subheader("""บอกประเภทอาหารที่แพ้และอาหารที่ต้องการตรวจสอบว่าทานได้ไหม แล้วเราจะให้คำตอบจากข้อมูลของเรา🍪🍤""")
user_input = st.text_input("ตัวอย่าง: น้องแพ้นม ตอนนี้จะให้ทานพิซซ่า ทานได้ไหม")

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
                        - ถ้ามีสารก่อภูมิแพ้ที่แพ้: ควรหลีกเลี่ยง (ชื่ออาหารภาษาไทย) มีส่วนผสมของ (ชื่อสารก่อภูมิแพ้ภาษาไทย) 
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
                    st.dataframe(found_df.drop(columns=["Sweetener","Allergens", "Prediction"]), use_container_width=True)
                    st.caption("ข้อมูลอาจมีข้อผิดพลาด หากไม่มั่นใจโปรดตรวจสอบกับร้านอาหารที่ทานอีกครั้ง ")
                    
            except Exception as e:
                st.error(f"เกิดข้อผิดพลาด: {e}")
    



