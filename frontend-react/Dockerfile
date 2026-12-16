FROM node:20-alpine

WORKDIR /app

COPY package.json ./
RUN npm install --omit=dev 2>/dev/null || true

COPY server.js index.html ./

EXPOSE 3000

CMD ["node", "server.js"]
