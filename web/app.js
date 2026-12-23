// --- PARTICLE BACKGROUND ---
const canvas = document.getElementById('bg-canvas');
const ctx = canvas.getContext('2d');
canvas.width = window.innerWidth;
canvas.height = window.innerHeight;

const particles = [];
for (let i = 0; i < 50; i++) {
    particles.push({
        x: Math.random() * canvas.width,
        y: Math.random() * canvas.height,
        r: Math.random() * 2 + 1,
        dx: (Math.random() - 0.5) * 0.5,
        dy: (Math.random() - 0.5) * 0.5,
        alpha: Math.random() * 0.5 + 0.1
    });
}

function drawParticles() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    particles.forEach(p => {
        p.x += p.dx;
        p.y += p.dy;
        if (p.x < 0 || p.x > canvas.width) p.dx *= -1;
        if (p.y < 0 || p.y > canvas.height) p.dy *= -1;
        
        ctx.beginPath();
        ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(168, 85, 247, ${p.alpha})`;
        ctx.fill();
    });
    requestAnimationFrame(drawParticles);
}
drawParticles();

// --- MATTER.JS GRAVITY PHASE ---
const Engine = Matter.Engine,
      Render = Matter.Render,
      Runner = Matter.Runner,
      Bodies = Matter.Bodies,
      Composite = Matter.Composite;

const engine = Engine.create();
const elements = document.querySelectorAll('.physics-element');
const domBodies = [];

// Create static floor and walls
const floor = Bodies.rectangle(window.innerWidth/2, window.innerHeight + 25, window.innerWidth, 50, { isStatic: true });
const leftWall = Bodies.rectangle(-25, window.innerHeight/2, 50, window.innerHeight, { isStatic: true });
const rightWall = Bodies.rectangle(window.innerWidth + 25, window.innerHeight/2, 50, window.innerHeight, { isStatic: true });

Composite.add(engine.world, [floor, leftWall, rightWall]);

// Create physics bodies for UI elements
elements.forEach((el, index) => {
    const w = parseInt(el.getAttribute('data-width'));
    const h = parseInt(el.getAttribute('data-height'));
    
    // Start them high up with random x offsets
    const x = window.innerWidth / 2 + (Math.random() - 0.5) * 300;
    const y = -100 - (index * 100); 
    
    const body = Bodies.rectangle(x, y, w, h, {
        restitution: 0.8, // Bounciness
        friction: 0.1,
        angle: (Math.random() - 0.5) * 0.5
    });
    
    domBodies.push({ dom: el, body: body, w, h });
    Composite.add(engine.world, body);
});

Runner.run(Runner.create(), engine);

let isPhase2 = false; // true once the elements have moved into the final layout

// Sync DOM elements to Physics bodies
function updateDOM() {
    if (!isPhase2) {
        domBodies.forEach(({ dom, body, w, h }) => {
            dom.style.width = w + 'px';
            dom.style.height = h + 'px';
            dom.style.left = (body.position.x - w/2) + 'px';
            dom.style.top = (body.position.y - h/2) + 'px';
            dom.style.transform = `rotate(${body.angle}rad)`;
        });
        requestAnimationFrame(updateDOM);
    }
}
updateDOM();

// --- PHASE 2 REORGANIZATION ---
setTimeout(() => {
    isPhase2 = true;
    
    // Completely destroy the physics world to free up the buttons
    Matter.World.clear(engine.world);
    Matter.Engine.clear(engine);
    
    // Add CSS transition class
    elements.forEach(el => el.classList.add('phase-2-transition'));
    
    // Apply strict layout classes
    document.getElementById('logo').className = 'physics-element phase-2-transition layout-logo';
    document.getElementById('upload-btn').className = 'physics-element button phase-2-transition layout-upload';
    document.getElementById('sample-btn').className = 'physics-element button phase-2-transition layout-sample';
    document.getElementById('process-btn').className = 'physics-element button primary phase-2-transition layout-process';
    document.getElementById('output-area').className = 'physics-element panel phase-2-transition layout-panel';
    if (uploadedFile) document.getElementById('output-area').classList.add('visible'); // chosen while things were still falling
    document.body.classList.add('settled');
    
}, 4000);

// --- INTERACTIONS ---
const fileInput = document.getElementById('file-input');
const uploadBtn = document.getElementById('upload-btn'); // Renamed for clarity
const outputContent = document.getElementById('output-content');
const placeholderText = document.querySelector('.placeholder-text');
const processBtn = document.getElementById('process-btn');
const sampleBtn = document.getElementById('sample-btn');
const spinner = document.getElementById('spinner');
const resultOverlay = document.getElementById('result-overlay');

const outputArea = document.getElementById('output-area');

let uploadedFile = null;

// --- HAIRSTYLE AND COLOUR ---
const styleSelect = document.getElementById('style-select');
const colours = document.getElementById('colours');
const colourName = document.getElementById('colour-name');
const working = document.getElementById('working');
let colour = null;       // chosen colour, "My own" at first
let attempt = 0;         // another number gives another version of the same hairstyle
let hasResult = false;   // once there is a result, a new choice is shown straight away

fetch('/options').then(reply => reply.json()).then(options => {
    options.styles.forEach(name => styleSelect.add(new Option(name, name)));
    options.colours.forEach(({ name, sample }) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = sample ? 'colour' : 'colour own';
        button.title = name;
        button.setAttribute('role', 'radio');
        button.setAttribute('aria-label', name);
        if (sample) button.style.background = sample;
        else button.textContent = name;
        button.addEventListener('click', () => {
            pickColour(name);
            showAgain();
        });
        colours.appendChild(button);
    });
    pickColour(options.colours[0].name);
});

function pickColour(name) {
    colour = name;
    colourName.textContent = name;
    colours.querySelectorAll('button').forEach(b => b.setAttribute('aria-checked', b.title === name));
}

function showAgain() {
    attempt = 0;
    if (hasResult) changeHair();
}
styleSelect.addEventListener('change', showAgain);

function setBusy(busy) {
    spinner.classList.toggle('hidden', !busy);
    working.classList.toggle('hidden', !busy);
    outputContent.classList.toggle('busy', busy);
    [processBtn, sampleBtn, styleSelect, ...colours.children].forEach(el => { el.disabled = busy; });
}

// Helper to convert base64 to Blob
async function base64ToBlob(base64) {
    const res = await fetch(base64);
    return await res.blob();
}

fileInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
        uploadedFile = e.target.files[0];
        const reader = new FileReader();
        reader.onload = function(event) {
            outputContent.style.backgroundImage = `url(${event.target.result})`;
            if (placeholderText) placeholderText.style.display = 'none';
            resultOverlay.classList.add('hidden');
            resultOverlay.innerHTML = '';
            hasResult = false;
            attempt = 0;
            outputArea.classList.add('visible'); // Show the panel
        }
        reader.readAsDataURL(uploadedFile);
    }
});

sampleBtn.addEventListener('click', async () => {
    try {
        spinner.classList.remove('hidden');
        outputArea.classList.add('visible'); // Show the panel early for the spinner
        const response = await fetch('/sample');
        const data = await response.json();
        spinner.classList.add('hidden');

        if (data.success) {
            outputContent.style.backgroundImage = `url(${data.image})`;
            if (placeholderText) placeholderText.style.display = 'none';
            resultOverlay.classList.add('hidden');
            
            // Convert to Blob so we can "upload" it
            const blob = await base64ToBlob(data.image);
            uploadedFile = new File([blob], data.filename, { type: 'image/png' });
            
            // Trigger process automatically
            processBtn.click();
        }
    } catch (err) {
        spinner.classList.add('hidden');
        alert("Error fetching sample: " + err.message);
    }
});

processBtn.addEventListener('click', () => {
    if (!uploadedFile) {
        alert("Please upload an image or click 'Try Example'.");
        return;
    }
    changeHair();
});

async function changeHair() {
    setBusy(true);
    resultOverlay.classList.add('hidden');

    const formData = new FormData();
    formData.append('image', uploadedFile);
    formData.append('style', styleSelect.value);
    formData.append('colour', colour);
    formData.append('attempt', attempt);

    try {
        const response = await fetch('/process', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();
        setBusy(false);

        if (data.success) {
            outputContent.style.backgroundImage = `url(${data.result_image})`;
            resultOverlay.innerHTML = report(data);
            resultOverlay.classList.remove('hidden');
            hasResult = data.face_found && !data.head_covered;
            const again = document.getElementById('again');
            if (again) again.addEventListener('click', () => {
                attempt += 1;
                changeHair();
            });
        } else {
            alert("Error: " + data.error);
        }
    } catch (err) {
        setBusy(false);
        alert("Server Error: Make sure server.py is running on http://localhost:5000");
        console.error(err);
    }
}

// The text next to the finished picture
function report(data) {
    const line = (name, value) => `<div class="line"><span>${name}:</span> <b>${value}</b></div>`;
    const problem = !data.face_found ? 'No face found, so nothing was changed. Try a clear photo taken from the front.'
        : data.head_covered ? 'Your head is covered, so nothing was changed. Try a photo without a hat or scarf.' : '';
    if (problem) {
        return `<div class="report"><h2>✨ AI Stylist Report</h2><p class="note">${problem}</p></div>`;
    }
    const notes = {
        photo: '<button type="button" id="again">↻ Try another version</button>',
        drawn: '<p class="note">This hair is drawn. For real-looking hair, turn on photo mode (see the README).</p>',
    };
    return `<div class="report"><h2>✨ AI Stylist Report</h2>
        ${line('Face shape', data.face_shape)}
        ${line('Your hair now', data.detected_hair)}
        ${line('Suggestion', `${data.recommended_style} hair suits ${/^[aeiou]/.test(data.face_shape) ? 'an' : 'a'} ${data.face_shape} face`)}
        ${line('Shown', `${data.hairstyle}, ${data.colour === 'My own' ? 'your own colour' : data.colour.toLowerCase()}`)}
        ${notes[data.method] || ''}</div>`;
}
