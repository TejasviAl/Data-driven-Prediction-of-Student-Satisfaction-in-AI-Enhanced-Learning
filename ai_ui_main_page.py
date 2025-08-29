import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
@st.cache_data
def load_data():
    df = pd.read_csv("ai_assistant_usage_student_life.csv")
    df['SessionDate'] = pd.to_datetime(df['SessionDate'], dayfirst=True)
    return df
df = load_data()

# App Title
st.markdown(
    "<h2 style='display: inline; color: white;'>📊 Data-Driven Prediction of Student Satisfaction in AI-Enhanced Learning</h2> ",
    unsafe_allow_html=True
)

# Sidebar Filters
discipline_filter = st.sidebar.multiselect("Filter by Discipline", df['Discipline'].unique())
task_filter = st.sidebar.multiselect("Filter by Task Type", df['TaskType'].unique())
assignment_filter = st.sidebar.multiselect("Filter by Assignment Completed", df['FinalOutcome'].unique())

# Apply Filters
filtered_df = df.copy()
if discipline_filter:
    filtered_df = filtered_df[filtered_df['Discipline'].isin(discipline_filter)]
if task_filter:
    filtered_df = filtered_df[filtered_df['TaskType'].isin(task_filter)]
if assignment_filter:
    filtered_df = filtered_df[filtered_df['FinalOutcome'].isin(assignment_filter)]

st.markdown("### ")  # Adds vertical space above cards

# === Scorecards Styling ===
st.markdown("""
<style>
.scorecard {
    background-color: #1e1e1e;
    border-left: 5px solid;
    border-radius: 8px;
    padding: 14px 18px;
    color: #ffffff;
    text-align: left;
    box-shadow: 1px 1px 8px rgba(0,0,0,0.25);
    font-family: 'Segoe UI', sans-serif;
    min-height: 80px;
    display: flex;
    flex-direction: column;
    justify-content: center;
}
.scorecard h4 {
    font-size: 13px;
    margin: 0;
    color: #b0b0b0;
    font-weight: 500;
    line-height: 1.1;
}
.scorecard p {
    font-size: 18px;
    font-weight: 600;
    margin: 6px 0 0;
    line-height: 1.1;
}
</style>
""", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(f"""
        <div class="scorecard" style="border-left-color: #3498db;">
            <h4>🧾 Total Sessions</h4>
            <p>{len(filtered_df)}</p>
        </div>
    """, unsafe_allow_html=True)

with col2:
    avg_len = filtered_df['SessionLengthMin'].mean()
    st.markdown(f"""
        <div class="scorecard" style="border-left-color: #e67e22;">
            <h4>⏱️ Avg. Session Length</h4>
            <p>{avg_len:.2f} min</p>
        </div>
    """, unsafe_allow_html=True)

with col3:
    avg_sat = filtered_df['SatisfactionRating'].mean()
    st.markdown(f"""
        <div class="scorecard" style="border-left-color: #2ecc71;">
            <h4>⭐ Avg. Satisfaction</h4>
            <p>{avg_sat:.2f} / 5</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown("### ")

# Visualization 1: Avg Satisfaction by Discipline
st.subheader("📈 Average Satisfaction by Discipline")
if not filtered_df.empty:
    avg_sat = filtered_df.groupby('Discipline')['SatisfactionRating'].mean().sort_values()
    st.bar_chart(avg_sat)
else:
    st.warning("No data available for selected filters.")

# Visualization 2: Session Length vs Satisfaction
st.subheader("📊 Session Length vs Satisfaction")
if not filtered_df.empty:
    fig, ax = plt.subplots()
    sns.scatterplot(data=filtered_df, x='SessionLengthMin', y='SatisfactionRating', hue='TaskType', ax=ax)
    st.pyplot(fig)
else:
    st.warning("No data available for selected filters.")

# Sunburst Visualization
st.markdown("### 🌞 AI Usage Breakdown (Sunburst View)")
if not filtered_df.empty:
    fig_sunburst = px.sunburst(
        filtered_df,
        path=['Discipline', 'TaskType', 'FinalOutcome'],
        values='SessionLengthMin',
        color='SatisfactionRating',
        color_continuous_scale='RdBu',
        title="Breakdown of AI Usage by Discipline, Task, and Outcome"
    )
    st.plotly_chart(fig_sunburst, use_container_width=True)
else:
    st.warning("No data available for selected filters.")

# Monthly Trend
st.markdown("### 📆 Monthly Session Trends")
filtered_df['Month'] = filtered_df['SessionDate'].dt.to_period('M').astype(str)
monthly_counts = filtered_df.groupby('Month').size().reset_index(name='Sessions')
fig4 = px.line(monthly_counts, x='Month', y='Sessions', markers=True,
               title="Sessions Per Month", line_shape='spline',
               color_discrete_sequence=['#e377c2'])
st.plotly_chart(fig4, use_container_width=True)

# ML Model: Predict Satisfaction
st.subheader("🧠 Predict Satisfaction from Session Data")

# Encode categoricals
df_ml = df.copy()
label_cols = ['StudentLevel', 'Discipline', 'TaskType', 'FinalOutcome', 'UsedAgain']
for col in label_cols:
    df_ml[col] = LabelEncoder().fit_transform(df_ml[col])

X = df_ml[['StudentLevel', 'Discipline', 'TaskType', 'AI_AssistanceLevel', 'SessionLengthMin', 'TotalPrompts', 'UsedAgain']]
y = df_ml['SatisfactionRating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

score = model.score(X_test, y_test)
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

st.write(f"Model R² Score: `{score:.2f}` (higher is better)")
st.write(f"Mean Absolute Error (MAE): `{mae:.2f}` (lower is better)")
st.write(f"Mean Squared Error (MSE): `{mse:.2f}` (lower is better)")

# Prediction Form
st.subheader("🔮 Predict Satisfaction")
with st.form("predict_form"):
    level = st.selectbox("Student Level", df['StudentLevel'].unique())
    disc = st.selectbox("Discipline", df['Discipline'].unique())
    task = st.selectbox("Task Type", df['TaskType'].unique())
    assist = st.slider("AI Assistance Level", 1, 5, 2)
    duration = st.number_input("Session Length (min)", min_value=1.0, value=20.0)
    used_again = st.selectbox("Used Again", df['UsedAgain'].unique())
    prompts = st.number_input("Total Prompts", min_value=1, value=5)
    submit = st.form_submit_button("Predict")

    if submit:
        level_val = LabelEncoder().fit(df['StudentLevel']).transform([level])[0]
        disc_val = LabelEncoder().fit(df['Discipline']).transform([disc])[0]
        task_val = LabelEncoder().fit(df['TaskType']).transform([task])[0]
        used_again_val = LabelEncoder().fit(df['UsedAgain']).transform([used_again])[0]
        X_new = [[level_val, disc_val, task_val, assist, duration, prompts, used_again_val]]
        prediction = model.predict(X_new)[0]
        st.success(f"📌 Predicted Satisfaction Rating: **{prediction:.2f} / 5**")
