import streamlit as st
import requests
import os

# Page configuration
st.set_page_config(page_title="RezpharmaCDSS", layout="wide")

# Environment variables
API_URL = os.environ.get("API_URL", "http://localhost:8000")

# Create two columns to match your screenshot layout
col1, col2 = st.columns([1, 2])

# ==========================================
# LEFT COLUMN: Inputs
# ==========================================
with col1:
    st.header("1. Patient Regimen")
    meds_input = st.text_area(
        "Current Medications (comma-separated):", 
        value="Warfarin, Aspirin, Amiodarone, Simvastatin, Clarithromycin",
        height=100
    )

    st.header("2. Live Lab Covariate (M3)")
    potassium = st.slider("Serum Potassium (K+) mEq/L:", 2.0, 6.0, 3.3, 0.1)

    st.write("") # Spacer
    run_button = st.button("Run Decision Support", type="primary", use_container_width=True)

# ==========================================
# RIGHT COLUMN: Dashboard & Results
# ==========================================
with col2:
    st.title("RezpharmaCDSS Clinical Dashboard")
    st.markdown("**Statistically Sound Polypharmacy Decision Support** | Fusing 2.85M DDIs, Kinetic GFR, and Bayesian PK/PD")
    st.caption(f"Connected to Backend: `{API_URL}`")
    
    st.write("---")

    if run_button:
        # Parse the medications
        drugs_list = [drug.strip() for drug in meds_input.split(',') if drug.strip()]
        
        if not drugs_list:
            st.error("Please enter at least one medication.")
        else:
            # Payload matching the PatientRegimen schema in your OpenAPI docs
            payload = {
                "patient_id": "streamlit_demo_01",
                "drugs": drugs_list
            }

            with st.spinner("Analyzing regimen against 2.85M DDI Knowledge Base..."):
                try:
                    # THE FIX: Strip trailing slash to prevent 404 errors
                    base_url = API_URL.rstrip('/')
                    endpoint = f"{base_url}/api/v1/m1/analyze"
                    
                    # Make the request
                    response = requests.post(endpoint, json=payload, timeout=30)
                    response.raise_for_status() # Raise exception for 4xx/5xx errors
                    
                    data = response.json()
                    st.success("✅ Analysis Complete!")
                    st.json(data)
                    
                except requests.exceptions.HTTPError as errh:
                    st.error(f"API HTTP Error: {errh}")
                    st.info("Check if the endpoint exists in your /docs page.")
                except requests.exceptions.ConnectionError as errc:
                    st.error(f"API Connection Error: {errc}")
                    st.info("Check if the API_URL variable is correct in Railway.")
                except requests.exceptions.Timeout as errt:
                    st.error(f"API Timeout Error: {errt}")
                except requests.exceptions.RequestException as err:
                    st.error(f"API Request Error: {err}")
                except Exception as e:
                    st.error(f"An unexpected error occurred: {e}")