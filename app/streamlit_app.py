# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# MULTIMODAL CONVERSATIONAL AI FOR E-COMMERCE
# STREAMLIT APPLICATION

from pathlib import Path
import time

import numpy as np
import pandas as pd
import streamlit as st
import torch
import open_clip

from ollama import chat
from openai import OpenAI

from PIL import Image

import re

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# APPLICATION CONFIGURATION

st.set_page_config(
    page_title="ChaMor Product Guide",
    page_icon="🛍️",
    layout="wide",
)

MODEL_NAME = "ViT-B-32-quickgelu"
PRETRAINED_CHECKPOINT = "openai"
LLM_MODEL = "llama3.1"
OPENAI_MODEL = "gpt-5-mini"

TEXT_WEIGHT = 0.60
IMAGE_WEIGHT = 0.40

CANDIDATE_K = 20
OUTPUT_K = 5


# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# DEFINE PROJECT PATHS

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

EMBEDDINGS_DIR = (
        PROJECT_ROOT
        / "artifacts"
        / "embeddings"
)

METADATA_DIR = (
        PROJECT_ROOT
        / "artifacts"
        / "metadata"
)

TEXT_EMBEDDINGS_PATH = (
        EMBEDDINGS_DIR
        / "clip_text_embeddings_2000.npy"
)

IMAGE_EMBEDDINGS_PATH = (
        EMBEDDINGS_DIR
        / "clip_image_embeddings_1996.npy"
)

PRODUCT_METADATA_PATH = (
        METADATA_DIR
        / "product_metadata_2000.csv"
)

IMAGE_MAPPING_PATH = (
        METADATA_DIR
        / "image_embedding_index_mapping.csv"
)


# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# SELECT COMPUTE DEVICE

def get_device():
    if torch.backends.mps.is_available():
        return "mps"

    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


DEVICE = get_device()

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# LOAD OPENCLIP MODEL

@st.cache_resource(show_spinner=False)
def load_clip_model():
    """
    Load and cache the OpenCLIP model, image preprocessing
    transform, and tokenizer.
    """

    model, _, image_preprocess = (
        open_clip.create_model_and_transforms(
            MODEL_NAME,
            pretrained=PRETRAINED_CHECKPOINT,
        )
    )

    model = model.to(DEVICE)
    model.eval()

    tokenizer = open_clip.get_tokenizer(
        MODEL_NAME
    )

    return (
        model,
        image_preprocess,
        tokenizer,
    )


# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# LOAD SAVED PROJECT ARTIFACTS

@st.cache_data(show_spinner=False)
def load_project_artifacts():
    """
    Load saved CLIP embeddings and product metadata.
    """

    text_embeddings = np.load(
        TEXT_EMBEDDINGS_PATH
    ).astype("float32")

    image_embeddings = np.load(
        IMAGE_EMBEDDINGS_PATH
    ).astype("float32")

    product_metadata = pd.read_csv(
        PRODUCT_METADATA_PATH
    )

    image_mapping = pd.read_csv(
        IMAGE_MAPPING_PATH
    )

    return (
        text_embeddings,
        image_embeddings,
        product_metadata,
        image_mapping,
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# SELECT LLM BACKEND

def use_openai_cloud():
    """
    Return True when an OpenAI API key is available through
    Streamlit secrets. Otherwise use the local Ollama backend.
    """

    try:
        return bool(
            st.secrets.get(
                "OPENAI_API_KEY",
                ""
            )
        )

    except Exception:
        return False

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# GENERATE RESPONSE WITH AVAILABLE LLM BACKEND

def generate_llm_response(
        system_message,
        user_prompt,
):
    """
    Use OpenAI when a Streamlit Cloud API key is available.
    Otherwise use the local Ollama Llama 3.1 model.
    """

    if use_openai_cloud():

        client = OpenAI(
            api_key=st.secrets[
                "OPENAI_API_KEY"
            ]
        )

        response = client.responses.create(
            model=OPENAI_MODEL,
            instructions=system_message,
            input=user_prompt,
        )

        return (
            response
            .output_text
            .strip()
        )

    response = chat(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_message,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
    )

    return (
        response
        .message
        .content
        .strip()
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# ENCODE NATURAL-LANGUAGE QUERY

def encode_text_query(
        query_text,
        model,
        tokenizer,
):
    """
    Encode and normalize a natural-language query using
    the project OpenCLIP text encoder.
    """

    tokens = tokenizer(
        [query_text]
    ).to(DEVICE)

    with torch.no_grad():
        query_embedding = model.encode_text(
            tokens
        )

        query_embedding = (
                query_embedding
                / query_embedding.norm(
            dim=-1,
            keepdim=True,
        )
        )

    return (
        query_embedding
        .cpu()
        .numpy()
        .astype("float32")[0]
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# ENCODE UPLOADED IMAGE

def encode_image_query(
        uploaded_image,
        model,
        image_preprocess,
):
    """
    Encode and normalize an uploaded image using the
    project OpenCLIP image encoder.
    """

    uploaded_image.seek(0)

    image = Image.open(
        uploaded_image
    ).convert("RGB")

    image_tensor = (
        image_preprocess(
            image
        )
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        image_embedding = model.encode_image(
            image_tensor
        )

        image_embedding = (
                image_embedding
                / image_embedding.norm(
            dim=-1,
            keepdim=True,
        )
        )

    return (
        image_embedding
        .cpu()
        .numpy()
        .astype("float32")[0]
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# NORMALIZE RETRIEVAL SCORES

def min_max_normalize(values):
    """
    Normalize an array to the range 0 to 1.
    """

    values = np.asarray(
        values,
        dtype="float32",
    )

    minimum = values.min()
    maximum = values.max()

    if np.isclose(
            minimum,
            maximum,
    ):
        return np.ones_like(
            values,
            dtype="float32",
        )

    return (
            (values - minimum)
            / (maximum - minimum)
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# RETRIEVE PRODUCTS FROM AN IMAGE QUERY

def retrieve_products_by_image(
        query_embedding,
        image_embeddings,
        image_mapping,
        product_metadata,
        output_k=OUTPUT_K,
):
    """
    Retrieve products whose saved CLIP image embeddings
    are most similar to the uploaded image.
    """

    image_scores = (
            image_embeddings
            @ query_embedding
    )

    top_indices = np.argsort(
        image_scores
    )[::-1][:output_k]

    metadata_lookup = {
        str(row["Uniq Id"]): row
        for _, row in product_metadata.iterrows()
    }

    result_rows = []

    for rank, image_index in enumerate(
            top_indices,
            start=1,
    ):

        mapping_row = image_mapping.iloc[
            int(image_index)
        ]

        product_id = str(
            mapping_row["Uniq Id"]
        )

        if product_id not in metadata_lookup:
            continue

        metadata = metadata_lookup[
            product_id
        ]

        result_rows.append(
            {
                "Uniq Id": product_id,
                "Product Name": metadata[
                    "Product Name"
                ],
                "Category Level 1": metadata[
                    "Category Level 1"
                ],
                "Selling Price": metadata.get(
                    "Selling Price",
                    np.nan,
                ),
                "Primary Image URL": metadata.get(
                    "Primary Image URL",
                    "",
                ),
                "Product Url": metadata.get(
                    "Product Url",
                    "",
                ),
                "rag_context": metadata[
                    "rag_context"
                ],
                "Image Similarity Score": float(
                    image_scores[
                        int(image_index)
                    ]
                ),
                "Rank": rank,
            }
        )

    return pd.DataFrame(
        result_rows
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# BUILD IMAGE-QUERY RAG EVIDENCE

def build_image_product_evidence(
        retrieved_products,
):
    """
    Convert image-retrieved products into a structured
    evidence packet for the local language model.
    """

    evidence_blocks = []

    for _, row in retrieved_products.iterrows():

        evidence_block = (
            f"PRODUCT RANK: {int(row['Rank'])}\n"
            f"PRODUCT NAME: {row['Product Name']}\n"
            f"CATEGORY: {row['Category Level 1']}\n"
            f"IMAGE SIMILARITY SCORE: "
            f"{row['Image Similarity Score']:.4f}\n"
            f"PRODUCT INFORMATION:\n"
            f"{row['rag_context']}"
        )

        evidence_blocks.append(
            evidence_block
        )

    return "\n\n".join(
        evidence_blocks
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# BUILD IMAGE-QUERY RAG PROMPT

def build_image_rag_prompt(
        product_evidence,
):
    """
    Build a grounded prompt for products retrieved from
    an uploaded image.
    """

    prompt = f"""
You are a helpful e-commerce product assistant.

A user uploaded an image. A CLIP-based retrieval system encoded
that image and compared its embedding with product-image embeddings
in the catalog. The ranked candidates below received the highest
similarity scores.

You do NOT have direct access to the uploaded image.
You have only the retrieval rankings, similarity scores,
and supplied product metadata.

Use only the supplied evidence.

Instructions:
- Use only the supplied retrieval rankings, similarity scores, and product metadata.
- Treat the highest-ranked product as the strongest retrieved candidate.
- Use the retrieval ranking as the primary basis for distinguishing stronger and weaker candidates.
- Numerical similarity scores may be reported, but do not interpret them beyond relative retrieval strength.
- Do not explain why CLIP considered two images visually similar.
- Do not claim that a higher similarity score proves any specific shared visual feature.
- Do not infer the contents, colors, shapes, materials, objects, or purpose of the uploaded image.
- Describe each retrieved product only from the supplied product metadata.
- Do not claim that a retrieved product shares a particular visual characteristic with the uploaded image unless that characteristic is explicitly supported by the available evidence.
- Do not infer the user's intended product category from the retrieved candidates.
- Do not invent or alter product categories, prices, features, ratings, availability, or other product details.
- If the retrieved candidates appear weak or inconsistent, say that the visual search produced uncertain matches.
- Keep the response concise and conversational.
- Keep the response to approximately 2 short paragraphs or 5-7 concise sentences.
- Briefly describe the top three retrieved candidates using supported product metadata.
- Mention the remaining candidates only as lower-ranked alternatives.
- Do not reproduce URLs or long metadata fields in the recommendation.

RETRIEVED PRODUCT EVIDENCE:
{product_evidence}

Summarize the strongest retrieved candidates using only this evidence.
"""

    return prompt.strip()

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# GENERATE IMAGE-QUERY LLM RESPONSE

def generate_image_rag_response(
        retrieved_products,
):
    """
    Generate a grounded explanation for products retrieved
    from an uploaded image.
    """

    evidence = build_image_product_evidence(
        retrieved_products
    )

    prompt = build_image_rag_prompt(
        evidence
    )

    return generate_llm_response(
        system_message=(
            "You are a careful e-commerce product assistant. "
            "You cannot directly see the user's uploaded image. "
            "A CLIP retrieval system has already analyzed the image. "
            "Use only the resulting rankings, similarity scores, and "
            "product metadata as evidence. "
            "Do not invent visual observations."
        ),
        user_prompt=prompt,
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# PERFORM REFINED HYBRID RETRIEVAL

def retrieve_products(
        query_embedding,
        text_embeddings,
        image_embeddings,
        product_metadata,
        image_mapping,
        candidate_k=CANDIDATE_K,
        output_k=OUTPUT_K,
):
    """
    Retrieve products using the selected refined hybrid
    text-and-image scoring strategy.

    The method first identifies strong candidates from both
    modalities, calculates actual text and image similarity
    for every eligible candidate, normalizes both score sets,
    and applies the selected 60/40 fusion weighting.
    """

    text_scores_all = (
            text_embeddings
            @ query_embedding
    )

    image_scores_all = (
            image_embeddings
            @ query_embedding
    )

    text_top_indices = np.argsort(
        text_scores_all
    )[::-1][:candidate_k]

    image_top_indices = np.argsort(
        image_scores_all
    )[::-1][:candidate_k]

    text_embedding_lookup = {
        str(row["Uniq Id"]): int(index)
        for index, row
        in product_metadata.iterrows()
    }

    image_embedding_lookup = {
        str(row["Uniq Id"]): int(
            row["Image Embedding Index"]
        )
        for _, row
        in image_mapping.iterrows()
    }

    candidate_product_ids = set()

    for text_index in text_top_indices:
        product_id = str(
            product_metadata.iloc[
                int(text_index)
            ]["Uniq Id"]
        )

        candidate_product_ids.add(
            product_id
        )

    for image_index in image_top_indices:
        product_id = str(
            image_mapping.iloc[
                int(image_index)
            ]["Uniq Id"]
        )

        candidate_product_ids.add(
            product_id
        )

    candidate_rows = []

    for product_id in candidate_product_ids:

        if (
                product_id not in text_embedding_lookup
                or product_id not in image_embedding_lookup
        ):
            continue

        text_index = (
            text_embedding_lookup[
                product_id
            ]
        )

        image_index = (
            image_embedding_lookup[
                product_id
            ]
        )

        metadata = product_metadata.iloc[
            text_index
        ]

        raw_text_score = float(
            text_scores_all[
                text_index
            ]
        )

        raw_image_score = float(
            image_scores_all[
                image_index
            ]
        )

        candidate_rows.append(
            {
                "Uniq Id": product_id,
                "Product Name": metadata[
                    "Product Name"
                ],
                "Category Level 1": metadata[
                    "Category Level 1"
                ],
                "Selling Price": metadata.get(
                    "Selling Price",
                    np.nan,
                ),
                "Primary Image URL": metadata.get(
                    "Primary Image URL",
                    "",
                ),
                "Product Url": metadata.get(
                    "Product Url",
                    "",
                ),
                "rag_context": metadata[
                    "rag_context"
                ],
                "Raw Text Score": raw_text_score,
                "Raw Image Score": raw_image_score,
            }
        )

    candidate_df = pd.DataFrame(
        candidate_rows
    )

    if candidate_df.empty:
        return candidate_df

    candidate_df[
        "Normalized Text Score"
    ] = min_max_normalize(
        candidate_df[
            "Raw Text Score"
        ].to_numpy()
    )

    candidate_df[
        "Normalized Image Score"
    ] = min_max_normalize(
        candidate_df[
            "Raw Image Score"
        ].to_numpy()
    )

    candidate_df[
        "Hybrid Score"
    ] = (
            TEXT_WEIGHT
            * candidate_df[
                "Normalized Text Score"
            ]
            + IMAGE_WEIGHT
            * candidate_df[
                "Normalized Image Score"
            ]
    )

    results = (
        candidate_df
        .sort_values(
            "Hybrid Score",
            ascending=False,
        )
        .head(output_k)
        .reset_index(drop=True)
    )

    results[
        "Rank"
    ] = range(
        1,
        len(results) + 1,
        )

    return results


# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# BUILD RAG EVIDENCE

def build_product_evidence(
        retrieved_products,
):
    """
    Convert retrieved products into a structured evidence
    packet for the local language model.
    """

    evidence_blocks = []

    for _, row in retrieved_products.iterrows():

        evidence_block = (
            f"PRODUCT RANK: {int(row['Rank'])}\n"
            f"PRODUCT NAME: {row['Product Name']}\n"
            f"CATEGORY: {row['Category Level 1']}\n"
            f"HYBRID RETRIEVAL SCORE: "
            f"{row['Hybrid Score']:.4f}\n"
            f"PRODUCT INFORMATION:\n"
            f"{row['rag_context']}"
        )

        evidence_blocks.append(
            evidence_block
        )

    return "\n\n".join(
        evidence_blocks
    )


# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# BUILD SELECTED FEW-SHOT PROMPT

def build_few_shot_prompt(
        user_query,
        product_evidence,
):
    """
    Build the selected few-shot grounded RAG prompt.
    """

    example = """
EXAMPLE

USER REQUEST:
a red backpack for a child

RETRIEVED PRODUCT EVIDENCE:
PRODUCT 1:
Product Name: Kids Red School Backpack
Color: Red
Category: Backpacks
About Product: Lightweight children's backpack with adjustable straps.

PRODUCT 2:
Product Name: Kids Adventure Backpack
Category: Backpacks
About Product: Children's backpack available in several designs.

GOOD RESPONSE:
The strongest match is the Kids Red School Backpack because the evidence explicitly identifies it as red and designed for children.

The Kids Adventure Backpack may also be appropriate for a child, but the supplied evidence does not confirm that it is available in red, so I would not describe it as a red option.
"""

    prompt = f"""
You are a helpful e-commerce product assistant.

Answer the user's shopping request using only the retrieved product evidence.

Instructions:
- Base product claims only on the supplied evidence.
- Do not infer colors, features, prices, availability, ratings, or other details that the evidence does not explicitly support.
- Recommend the strongest matching product first.
- Mention useful alternatives only when the evidence supports them.
- Explain briefly why each recommendation matches the request.
- Clearly distinguish exact matches from partial matches.
- Ignore unrelated marketplace boilerplate and malformed metadata.
- If the evidence does not adequately answer the request, say so.
- Keep the response concise and conversational.
- Keep the response to approximately 2 short paragraphs or 5-7 concise sentences.
- Do not reproduce URLs or long metadata fields in the recommendation.

{example}

NOW ANSWER THIS REQUEST:

USER REQUEST:
{user_query}

RETRIEVED PRODUCT EVIDENCE:
{product_evidence}

Provide the grounded product recommendation now.
"""

    return prompt.strip()


# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# GENERATE GROUNDED LLM RESPONSE

def generate_rag_response(
        user_query,
        retrieved_products,
):
    """
    Generate a grounded conversational recommendation
    using the local Llama 3.1 model.
    """

    evidence = build_product_evidence(
        retrieved_products
    )

    prompt = build_few_shot_prompt(
        user_query=user_query,
        product_evidence=evidence,
    )

    return generate_llm_response(
        system_message=(
            "You are a careful e-commerce product assistant. "
            "Use retrieved product evidence as the factual basis "
            "for recommendations and do not invent unsupported details."
        ),
        user_prompt=prompt,
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# FORMAT PRODUCT DETAILS FOR DISPLAY

def format_product_details(rag_context):
    """
    Convert the stored RAG context into a cleaner,
    human-readable product-details display.
    """

    if not isinstance(rag_context, str) or not rag_context.strip():
        return "No additional product details are available."

    labels = [
        "Product Name",
        "Category",
        "Selling Price",
        "Model Number",
        "About Product",
        "Product Specification",
        "Technical Details",
        "Product URL",
    ]

    label_pattern = "|".join(
        re.escape(label)
        for label in labels
    )

    pattern = (
        rf"({label_pattern}):\s*"
        rf"(.*?)"
        rf"(?=(?:{label_pattern}):|$)"
    )

    matches = re.findall(
        pattern,
        rag_context,
        flags=re.DOTALL,
    )

    details = {
        label: value.strip()
        for label, value in matches
        if value.strip()
    }

    output = []

    simple_fields = [
        "Product Name",
        "Category",
        "Selling Price",
        "Model Number",
    ]

    for field in simple_fields:
        if field in details:
            output.append(
                f"**{field}:** {details[field]}"
            )

    if "About Product" in details:

        about_items = [
            item.strip()
            for item in details[
                "About Product"
            ].split("|")
            if item.strip()
               and "make sure this fits" not in item.lower()
        ]

        if about_items:

            output.append(
                "\n**About Product:**"
            )

            for item in about_items:
                output.append(
                    f"- {item}"
                )

    if "Product Specification" in details:

        spec_items = [
            item.strip()
            for item in details[
                "Product Specification"
            ].split("|")
            if item.strip()
        ]

        if spec_items:

            output.append(
                "\n**Product Specifications:**"
            )

            for item in spec_items:

                cleaned_item = re.sub(
                    r"(?<=[a-z])(?=[A-Z])",
                    " ",
                    item,
                )

                cleaned_item = re.sub(
                    r"(?<=\d)(?=[A-Za-z])",
                    " ",
                    cleaned_item,
                )

                cleaned_item = re.sub(
                    r":(?=\S)",
                    ": ",
                    cleaned_item,
                )

                output.append(
                    f"- {cleaned_item}"
                )

    if "Product URL" in details:
        output.append(
            f"\n**Product URL:** {details['Product URL']}"
        )

    return "\n".join(
        output
    )

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# LOAD APPLICATION RESOURCES

try:

    with st.spinner(
            "Loading multimodal retrieval system..."
    ):

        (
            clip_model,
            clip_image_preprocess,
            clip_tokenizer,
        ) = load_clip_model()

        (
            text_embeddings,
            image_embeddings,
            product_metadata,
            image_mapping,
        ) = load_project_artifacts()

except Exception as exc:

    st.error(
        "The project artifacts or CLIP model could not be loaded."
    )

    st.exception(exc)
    st.stop()


# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# APPLICATION HEADER

st.markdown(
    """
<style>
.chamor-banner {
    background: linear-gradient(
        90deg,
        #174A7E 0%,
        #2F6FA3 45%,
        #2E8B57 100%
    );
    padding: 30px 34px;
    border-radius: 20px;
    margin-bottom: 18px;
    text-align: center;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.10);
}

.chamor-title {
    color: white;
    font-size: 2.7rem;
    font-weight: 700;
    line-height: 1.1;
    margin-bottom: 8px;
}

.chamor-subtitle {
    color: white;
    font-size: 1.15rem;
    font-weight: 500;
    opacity: 0.96;
}

div[data-testid="stTabs"] button[role="tab"] {
    font-size: 1.08rem;
    font-weight: 700;
    padding-left: 2rem;
    padding-right: 2rem;
}

div[data-testid="stTabs"] div[role="tablist"] {
    justify-content: center;
    gap: 1.5rem;
}

div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #174A7E !important;
    border-bottom-color: #174A7E !important;
}

div[data-testid="stTabs"] div[data-baseweb="tab-highlight"] {
    background-color: #174A7E !important;
}

div[data-testid="stForm"] {
    background-color: #F5F8FC;
    border: 1px solid #DCE5EF;
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
}
div[data-testid="stTextInput"] label p {
    font-weight: 700;
    font-size: 1.15rem;
}
div[data-testid="stMarkdownContainer"] p {
    font-size: 1.05rem;
    line-height: 1.6;
}

div[data-testid="stFileUploader"] label p {
    font-weight: 700;
    font-size: 1.15rem;
}

.st-key-image_upload_panel {
    background-color: #F5F8FC;
    border: 1px solid #DCE5EF;
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
    margin-bottom: 1rem;
}


</style>

<div class="chamor-banner">
    <div class="chamor-title">
        ChaMor Product Guide
    </div>
    <div class="chamor-subtitle">
        AI-powered multimodal product discovery
    </div>
</div>
""",
    unsafe_allow_html=True,
)

st.write(
    "Describe what you are looking for or upload an image. "
    "ChaMor combines multimodal retrieval with grounded local AI "
    "to identify and explain relevant products."
)

# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# SEARCH MODES

text_tab, image_tab = st.tabs(
    [
        "Describe a Product",
        "Upload an Image",
    ]
)

with text_tab:

    with st.form(
            "product_search_form"
    ):

        user_query = st.text_input(
            "What product options can we help you find?",
            placeholder="For example: a pink lunch box",
        )

        search_submitted = st.form_submit_button(
            "Find Products"
        )

    if search_submitted:

        cleaned_query = user_query.strip()

        if not cleaned_query:

            st.warning(
                "Please enter a product request."
            )

        else:

            try:

                overall_start = time.perf_counter()

                with st.spinner(
                        "Understanding your request..."
                ):

                    query_embedding = encode_text_query(
                        cleaned_query,
                        clip_model,
                        clip_tokenizer,
                    )

                with st.spinner(
                        "Searching product text and images..."
                ):

                    retrieved_products = retrieve_products(
                        query_embedding=query_embedding,
                        text_embeddings=text_embeddings,
                        image_embeddings=image_embeddings,
                        product_metadata=product_metadata,
                        image_mapping=image_mapping,
                    )

                if retrieved_products.empty:

                    st.warning(
                        "No eligible products were retrieved."
                    )

                    st.stop()

                with st.spinner(
                        "Generating grounded recommendation..."
                ):

                    rag_response = generate_rag_response(
                        user_query=cleaned_query,
                        retrieved_products=retrieved_products,
                    )

                overall_seconds = (
                        time.perf_counter()
                        - overall_start
                )

                st.subheader(
                    "ChaMor's Recommendation"
                )

                st.markdown(
                    f"""
                    <div style="
                        font-size: 1.08rem;
                        line-height: 1.65;
                        margin-bottom: 1rem;
                    ">
                        {rag_response}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.subheader(
                    "Top Product Matches"
                )

                for _, product in retrieved_products.iterrows():

                    with st.container(
                            border=True
                    ):

                        col1, col2 = st.columns(
                            [1, 3]
                        )

                        with col1:

                            image_url = product[
                                "Primary Image URL"
                            ]

                            if (
                                    isinstance(image_url, str)
                                    and image_url.strip()
                            ):

                                st.image(
                                    image_url,
                                    width=160,
                                )

                        with col2:

                            st.markdown(
                                f"### {int(product['Rank'])}. "
                                f"{product['Product Name']}"
                            )

                            st.write(
                                f"**Category:** "
                                f"{product['Category Level 1']}"
                            )

                            selling_price = product[
                                "Selling Price"
                            ]

                            if pd.notna(
                                    selling_price
                            ):

                                st.write(
                                    f"**Price:** "
                                    f"{selling_price}"
                                )

                            st.write(
                                f"**Hybrid score:** "
                                f"{product['Hybrid Score']:.3f}"
                            )

                            with st.expander(
                                    "View Product Details"
                            ):
                                st.markdown(
                                    format_product_details(
                                        product["rag_context"]
                                    )
                                )

                            product_url = product[
                                "Product Url"
                            ]

                            if (
                                    isinstance(product_url, str)
                                    and product_url.startswith("http")
                            ):

                                st.link_button(
                                    "View Product",
                                    product_url,
                                )

                st.caption(
                    f"Search and response completed in "
                    f"{overall_seconds:.2f} seconds."
                )

            except Exception as exc:

                st.error(
                    "The product search could not be completed."
                )

                st.exception(
                    exc
                )

with image_tab:

    with st.container(
            key="image_upload_panel"
    ):

        uploaded_image = st.file_uploader(
            "What product image can we help you match?",
            type=[
                "jpg",
                "jpeg",
                "png",
                "webp",
            ],
        )

    if uploaded_image is not None:

        st.image(
            uploaded_image,
            caption="Uploaded query image",
            width=280,
        )

        image_search_submitted = st.button(
            "Find Similar Products"
        )

        if image_search_submitted:

            try:

                overall_start = (
                    time.perf_counter()
                )

                with st.spinner(
                        "Encoding uploaded image..."
                ):

                    image_query_embedding = (
                        encode_image_query(
                            uploaded_image=uploaded_image,
                            model=clip_model,
                            image_preprocess=(
                                clip_image_preprocess
                            ),
                        )
                    )

                with st.spinner(
                        "Searching visually similar products..."
                ):

                    image_results = (
                        retrieve_products_by_image(
                            query_embedding=(
                                image_query_embedding
                            ),
                            image_embeddings=(
                                image_embeddings
                            ),
                            image_mapping=(
                                image_mapping
                            ),
                            product_metadata=(
                                product_metadata
                            ),
                        )
                    )

                if image_results.empty:

                    st.warning(
                        "No visually similar products were retrieved."
                    )

                    st.stop()

                with st.spinner(
                        "Generating grounded explanation..."
                ):

                    image_rag_response = (
                        generate_image_rag_response(
                            image_results
                        )
                    )

                overall_seconds = (
                        time.perf_counter()
                        - overall_start
                )

                st.subheader(
                    "ChaMor's Recommendation"
                )

                st.markdown(
                    f"""
                    <div style="
                        font-size: 1.08rem;
                        line-height: 1.65;
                        margin-bottom: 1rem;
                    ">
                        {image_rag_response}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.subheader(
                    "Visually Similar Products"
                )

                for _, product in (
                        image_results.iterrows()
                ):

                    with st.container(
                            border=True
                    ):

                        col1, col2 = st.columns(
                            [1, 3]
                        )

                        with col1:

                            image_url = product[
                                "Primary Image URL"
                            ]

                            if (
                                    isinstance(
                                        image_url,
                                        str,
                                    )
                                    and image_url.strip()
                            ):

                                st.image(
                                    image_url,
                                    width=160,
                                )

                        with col2:

                            st.markdown(
                                f"### {int(product['Rank'])}. "
                                f"{product['Product Name']}"
                            )

                            st.write(
                                f"**Category:** "
                                f"{product['Category Level 1']}"
                            )

                            selling_price = product[
                                "Selling Price"
                            ]

                            if pd.notna(
                                    selling_price
                            ):

                                st.write(
                                    f"**Price:** "
                                    f"{selling_price}"
                                )

                            st.write(
                                f"**Image similarity:** "
                                f"{product['Image Similarity Score']:.3f}"
                            )

                            with st.expander(
                                    "View Product Details"
                            ):
                                st.markdown(
                                    format_product_details(
                                        product["rag_context"]
                                    )
                                )

                            product_url = product[
                                "Product Url"
                            ]

                            if (
                                    isinstance(
                                        product_url,
                                        str,
                                    )
                                    and product_url.startswith(
                                "http"
                            )
                            ):

                                st.link_button(
                                    "View Product",
                                    product_url,
                                )

                st.caption(
                    f"Image search and response completed in "
                    f"{overall_seconds:.2f} seconds."
                )

            except Exception as exc:

                st.error(
                    "The image search could not be completed."
                )

                st.exception(
                    exc
                )


# ADSP 32027 - GENERATIVE AI: PRINCIPLES AND APPLICATIONS
# FINAL PROJECT
# APPLICATION DETAILS

with st.expander(
        "About this prototype"
):

    st.write(
        "This prototype uses OpenCLIP to encode the user's "
        "natural-language request into the same embedding space "
        "used for the product corpus."
    )

    st.write(
        "The retrieval layer combines product-text similarity "
        "and product-image similarity using the selected "
        "60% text and 40% image prototype weighting."
    )

    st.write(
        "The top retrieved products provide grounded evidence "
        "to the language-model layer. Local execution uses "
        "Llama 3.1 through Ollama, while the hosted Streamlit "
        "deployment uses OpenAI for cloud-accessible inference."
    )

    st.write(
        "The current development corpus contains 2,000 products "
        "drawn from four major product categories."
    )