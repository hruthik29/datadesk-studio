# Keep node:24-slim for your project!
FROM node:24-slim

WORKDIR /app

# Copy package metadata first to optimize Docker layer caching
COPY package*.json ./

# Installs http-proxy-middleware and all listed dependencies
RUN npm install


# Copy application files (including server.mjs, index.html, app.js)
COPY . .

# Keep your original port!
EXPOSE 5500

CMD ["node", "server.mjs"]