import os
import gradio as gr
import joblib

# Load the trained model
model = joblib.load("loan_approval_model.pkl")

# Prediction Function
def predict_loan(applicant_name,
                 no_of_dependents,
                 education,
                 self_employed,
                 income_annum,
                 loan_amount,
                 loan_term,
                 cibil_score,
                 residential_assets_value,
                 commercial_assets_value,
                 luxury_assets_value,
                 bank_asset_value):

    # Convert categorical values into numeric
    education = 1 if education == "Graduate" else 0
    self_employed = 1 if self_employed == "Yes" else 0

    prediction = model.predict([[
        no_of_dependents,
        education,
        self_employed,
        income_annum,
        loan_amount,
        loan_term,
        cibil_score,
        residential_assets_value,
        commercial_assets_value,
        luxury_assets_value,
        bank_asset_value
    ]])

    if prediction[0] == 1:
        return f"Result: Congratulations {applicant_name}! Your loan is likely to be Approved."
    else:
        return f"Result: Sorry {applicant_name}. Your loan is likely to be Rejected."


# Gradio Interface
interface = gr.Interface(
    fn=predict_loan,
    inputs=[
        gr.Textbox(label="Applicant Name", placeholder="Enter Applicant Name"),
        gr.Number(label="Number of Dependents"),
        gr.Radio(["Graduate", "Not Graduate"], label="Education"),
        gr.Radio(["Yes", "No"], label="Self Employed"),
        gr.Number(label="Annual Income"),
        gr.Number(label="Loan Amount"),
        gr.Number(label="Loan Term"),
        gr.Number(label="CIBIL Score"),
        gr.Number(label="Residential Assets Value"),
        gr.Number(label="Commercial Assets Value"),
        gr.Number(label="Luxury Assets Value"),
        gr.Number(label="Bank Asset Value"),
    ],
    outputs=gr.Text(label="Prediction"),
    title="🏦 Loan Approval Prediction System",
    description=(
        "### **Student Details:**\n"
        "**Name:** Palak\n\n"
        "**Roll No:** 28240290\n\n"
        "**College Name:** Panipat Institute of Engineering and Technology\n\n"
        "---\n"
        "**Instructions:** Enter applicant details to predict whether the loan will be approved or rejected."
    ),
    article="*BTech CSE Machine Learning Project*"
)

if __name__ == "__main__":
    interface.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860))
    )