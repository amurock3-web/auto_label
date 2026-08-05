import cv2
import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

# ── load ResNet50 ────────────────────────────────────
def load_embedding_model():
    print("Loading ResNet50 embedding model...")
    
    # load pretrained ResNet50
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    
    # remove last classification layer
    # output is now 2048-dim embedding instead of 1000-class prediction
    model = torch.nn.Sequential(*list(resnet.children())[:-1])
    model.eval()  # set to inference mode
    
    print("ResNet50 loaded — embedding size: 2048")
    return model

# ── image preprocessing ──────────────────────────────
# ResNet50 expects images normalized to ImageNet stats
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),      # ResNet input size
    transforms.ToTensor(),              # convert to tensor
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],     # ImageNet mean
        std=[0.229, 0.224, 0.225]       # ImageNet std
    )
])

# ── extract embedding from one region ────────────────
def get_embedding(img_cv, elem, model):
    # crop the region from image
    row_min = max(0, elem['row_min'])
    row_max = min(img_cv.shape[0], elem['row_max'])
    col_min = max(0, elem['col_min'])
    col_max = min(img_cv.shape[1], elem['col_max'])

    crop = img_cv[row_min:row_max, col_min:col_max]

    # skip if crop is too small
    if crop.shape[0] < 5 or crop.shape[1] < 5:
        return None

    # convert BGR (OpenCV) to RGB (PIL)
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(crop_rgb)

    # preprocess
    tensor = preprocess(pil_img).unsqueeze(0)  # add batch dim

    # get embedding
    with torch.no_grad():
        embedding = model(tensor)

    # flatten to 1D vector
    embedding = embedding.squeeze().numpy()
    return embedding

# ── cosine similarity ────────────────────────────────
def cosine_similarity(emb_a, emb_b):
    # dot product divided by product of magnitudes
    dot = np.dot(emb_a, emb_b)
    norm_a = np.linalg.norm(emb_a)
    norm_b = np.linalg.norm(emb_b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

# ── compare two regions visually ─────────────────────
def compare_visual(img_t, img_p, t_elem, p_elem,
                   model, threshold=0.75):
    emb_t = get_embedding(img_t, t_elem, model)
    emb_p = get_embedding(img_p, p_elem, model)

    if emb_t is None or emb_p is None:
        return None, None  # skip tiny regions

    similarity = cosine_similarity(emb_t, emb_p)
    is_different = similarity < threshold

    return similarity, is_different