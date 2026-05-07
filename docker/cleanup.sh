#!/bin/bash
# Docker cleanup script - removes only resources related to this project
# Safe to run in shared environments

PROJECT_IMAGES=("benchmark-generator" "benchmark-evaluator")

echo "🧹 Cleaning project-specific Docker resources..."
echo ""

# Remove stopped containers created from our images
echo "Removing stopped containers from project images..."
REMOVED_CONTAINERS=0
for image in "${PROJECT_IMAGES[@]}"; do
    CONTAINERS=$(docker ps -a -q --filter "ancestor=$image" 2>/dev/null)
    if [ -n "$CONTAINERS" ]; then
        echo "  Removing containers from $image..."
        docker rm $CONTAINERS
        REMOVED_CONTAINERS=$((REMOVED_CONTAINERS + $(echo $CONTAINERS | wc -w)))
    fi
done
echo "  ✓ Removed $REMOVED_CONTAINERS containers"
echo ""

# Remove old versions of our project images (keep latest)
echo "Removing old project image versions..."
REMOVED_IMAGES=0
for image in "${PROJECT_IMAGES[@]}"; do
    # Get all image IDs for this image (excluding the latest tag)
    OLD_IMAGES=$(docker images --filter=reference="$image" --format "{{.ID}}" | tail -n +2 2>/dev/null)
    if [ -n "$OLD_IMAGES" ]; then
        echo "  Removing old versions of $image..."
        docker rmi $OLD_IMAGES 2>/dev/null || true
        REMOVED_IMAGES=$((REMOVED_IMAGES + $(echo $OLD_IMAGES | wc -w)))
    fi
done
echo "  ✓ Removed $REMOVED_IMAGES old image versions"
echo ""

# Show current images
echo "📊 Current project images:"
for image in "${PROJECT_IMAGES[@]}"; do
    docker images --filter=reference="$image" --format "table {{.Repository}}\t{{.Tag}}\t{{.Size}}\t{{.CreatedSince}}"
done

echo ""
echo "✅ Project cleanup complete!"
echo ""
echo "💡 Current project images are kept. Rebuild with:"
echo "   docker build -t benchmark-generator -f docker/Dockerfile.benchmark ."
echo "   docker build -t benchmark-evaluator -f docker/Dockerfile.evaluate ."
