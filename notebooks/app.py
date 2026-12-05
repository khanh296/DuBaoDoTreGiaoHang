
import streamlit as st

st.title("Dự đoán độ trễ giao hàng")

distance = st.number_input(
    "Khoảng cách giao hàng (km)",
    min_value=0.0
)

delivery_time = st.number_input(
    "Thời gian giao hàng dự kiến (giờ)",
    min_value=0.0
)

if st.button("Dự đoán"):
    st.success("Đã nhận dữ liệu!")
    st.write("Khoảng cách:", distance, "km")
