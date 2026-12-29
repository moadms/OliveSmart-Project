FROM node:20-alpine

WORKDIR /app

COPY package.json ./
RUN npm install --omit=dev 2>/dev/null || true

COPY server.js index.html demo_drone_flight.mp4 demo_drone_orthophoto.jpg olivesmart_promo_intro.mp4 satellite_trees_detected.jpg ./
COPY samples ./samples

EXPOSE 3000

CMD ["node", "server.js"]
