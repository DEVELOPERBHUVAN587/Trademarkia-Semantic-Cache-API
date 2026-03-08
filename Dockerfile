# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies required for FAISS and shared libraries
RUN apt-get update && apt-get install -y \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt .

# Install any needed packages specified in requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy the current directory contents into the container at /app
COPY . .

# Create the data directory to ensure persistence works inside the container
RUN mkdir -p /app/data

# Make port 8000 available to the world outside this container
EXPOSE 8000

# Run uvicorn when the container launches
# 0.0.0.0 is required to allow external access to the container
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]