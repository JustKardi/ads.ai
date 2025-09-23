import json
import random

# --- Sample pools ---
products = [
    "Electric Kettle", "Running Shoes", "Coffee Maker", "Smartphone",
    "Gaming Laptop", "Headphones", "Smartwatch", "Electric Bike",
    "Sofa", "Smart TV", "Fitness Tracker", "Blender", "Camera"
]

styles = [
    "Modern, Minimalist", "Sporty, Energetic", "Sleek, Professional",
    "Futuristic, Bold", "Cozy, Modern", "Eco-Friendly, Adventurous",
    "Dark, Edgy", "Colorful, Fun"
]

companies = [
    "HotBrew", "SprintX", "BrewEase", "NovaTech", "HyperCore",
    "SoundSphere", "FitPulse", "GreenRide", "HomeHaven", "VisionMax",
    "ElectroLux", "TechNova"
]

headers = [
    "Step Into Comfort", "Brew Perfection", "Power in Your Pocket",
    "Unleash the Game", "Hear Every Detail", "Track Every Step",
    "Time, Smarter", "Ride the Future", "Comfort That Lasts",
    "Cinema at Home", "Blend in Style", "Capture Life"
]

ctas = [
    "Shop Now", "Buy Today", "Order Now", "Get Yours", "Play Without Limits",
    "Listen Now", "Get Fit Today", "Start Riding", "Relax Today", "Stream Now"
]

# --- Function to generate a single ad ---
def generate_ad():
    product = random.choice(products)
    price = f"${random.randint(20, 1500)}.99"
    style = random.choice(styles)
    company = random.choice(companies)
    header = random.choice(headers)
    body = f"A {style.lower()} {product.lower()} from {company} for only {price}."
    cta = random.choice(ctas)

    input_text = f"Product: {product} Price: {price} Style: {style}"
    output_text = f"Header: {header}\nCompany: {company}\nBody: {body}\nCTA: {cta}"

    return {"input": input_text, "output": output_text}

# --- Generate dataset ---
dataset_size = 1500  # change to 1000+ if you want more
dataset = [generate_ad() for _ in range(dataset_size)]

# --- Save to JSON ---
with open("ads_dataset.json", "w") as f:
    json.dump(dataset, f, indent=2)

print(f"Generated {dataset_size} ads in ads_dataset.json")
