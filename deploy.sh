#!/bin/bash

# Azure MLOps Pipeline Deployment Script
set -e

REPO_NAME="azure-ml-ops-pipeline"
REPO_DESCRIPTION="End-to-end MLOps pipeline with Azure ML for automated model training, deployment, and monitoring"

echo "🤖 Deploying $REPO_NAME to GitHub..."

# Initialize git repository
git init
git add .
git commit -m "Initial commit: Azure MLOps Pipeline

- Complete MLOps pipeline with Azure Machine Learning
- Automated model training and validation
- CI/CD integration with Azure DevOps
- Model monitoring and drift detection
- A/B testing and canary deployments
- Enterprise-grade security and compliance"

# Create GitHub repository
gh repo create $REPO_NAME --public --description "$REPO_DESCRIPTION" --confirm

# Set remote and push
git branch -M main
git remote add origin https://github.com/Lokesh5055d/$REPO_NAME.git
git push -u origin main

echo "✅ Successfully deployed $REPO_NAME to GitHub"
echo "🔗 Repository URL: https://github.com/Lokesh5055d/$REPO_NAME"