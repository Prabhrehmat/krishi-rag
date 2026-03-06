import React, { useState } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { UploadCloud, Loader2, Leaf, Search, Zap, ShieldCheck } from "lucide-react";
import "./App.css";

/* LLM SCORE CIRCLE */

const ScoreCircle = ({ score, label, color }) => {
  const radius = 35;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (score / 10) * circumference;

  return (
    <div className="score-item">
      <div className="svg-container">
        <svg width="100" height="100">
          <circle cx="50" cy="50" r={radius} className="circle-bg" />
          <motion.circle
            cx="50"
            cy="50"
            r={radius}
            className="circle-progress"
            style={{ stroke: color, strokeDasharray: circumference }}
            initial={{ strokeDashoffset: circumference }}
            animate={{ strokeDashoffset: offset }}
            transition={{ duration: 1 }}
          />
        </svg>
        <span className="score-text">{score}/10</span>
      </div>
      <p>{label}</p>
    </div>
  );
};

/* CROP CARD */

const CropCard = ({ crop }) => (
  <div className="crop-card">
    🌾 {crop.charAt(0).toUpperCase() + crop.slice(1)}
  </div>
);

/* EXTRACT CROPS FROM ANSWER */

function extractCrops(text) {

  const cropList = [
    "wheat",
    "rice",
    "barley",
    "maize",
    "mustard",
    "gram",
    "chana",
    "soybean",
    "cotton",
    "sugarcane",
    "oats",
    "millet"
  ];

  const detected = cropList.filter(crop =>
    text.toLowerCase().includes(crop)
  );

  return [...new Set(detected)];
}

function App() {

  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [evaluation, setEvaluation] = useState(null);
  const [crops, setCrops] = useState([]);
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);

  /* FILE UPLOAD */

  const handleUpload = async () => {

    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    setUploading(true);

    try {

      await fetch("http://127.0.0.1:8000/upload", {
        method: "POST",
        body: formData
      });

      alert("Soil report uploaded successfully 🌱");

    } catch {

      alert("Upload failed");

    }

    setUploading(false);
  };

  /* ASK QUESTION */

  const handleAsk = async () => {

    if (!question) return;

    setLoading(true);

    try {

      const res = await fetch(`http://127.0.0.1:8000/ask?query=${question}`);
      const data = await res.json();

      setAnswer(data.answer);
      setEvaluation(data.evaluation);

      const foundCrops = extractCrops(data.answer);
      setCrops(foundCrops);

    } catch {

      setAnswer("Server connection failed.");

    }

    setLoading(false);
  };

  return (

    <div className="farm-bg">

      <div className="overlay" />

      <motion.div
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        className="container"
      >

        <header className="header">

          <Leaf className="leaf-icon" />

          <h1>Krishi<span>RAG</span></h1>

          <p>AI Powered Soil Intelligence</p>

        </header>

        <div className="grid">

          {/* LEFT PANEL */}

          <div className="left">

            <div className="card">

              <label>
                <UploadCloud size={18} /> Upload Soil Report
              </label>

              <div className="upload">

                <input
                  type="file"
                  id="fileInput"
                  hidden
                  onChange={(e) => setFile(e.target.files[0])}
                />

                <label htmlFor="fileInput" className="file-btn">
                  {file ? file.name : "Choose PDF"}
                </label>

                <button onClick={handleUpload}>
                  {uploading ? <Loader2 className="spin" /> : "Upload"}
                </button>

              </div>

            </div>

            <div className="card">

              <label>
                <Search size={18}/> Ask Question
              </label>

              <textarea
                placeholder="Example: Which crops grow best in this soil?"
                value={question}
                onChange={(e)=>setQuestion(e.target.value)}
              />

              <button
                className="ask-btn"
                onClick={handleAsk}
                disabled={loading}
              >

                {loading
                  ? <Loader2 className="spin"/>
                  : <><Zap size={18}/> Analyze</>
                }

              </button>

            </div>

          </div>

          {/* RIGHT PANEL */}

          <div className="right">

            <AnimatePresence>

              {loading ? (

                <div className="empty">

                  <Zap size={40}/>

                  <p>Analyzing soil data...</p>

                </div>

              ) : answer ? (

                <motion.div initial={{opacity:0}} animate={{opacity:1}}>

                  <div className="analysis">

                    <h3>
                      <ShieldCheck size={20}/> Agronomist Analysis
                    </h3>

                    <div className="answer-box">

                      {answer}

                    </div>

                  </div>

                  {/* SOIL HEALTH BAR */}

                  <div className="health">

                    <p>Soil Health Score</p>

                    <div className="health-bar">
                      <div className="health-fill" style={{width:"70%"}}/>
                    </div>

                  </div>

                  {/* CROPS */}

                  <div className="crops">

                    <h4>Recommended Crops</h4>

                    <div className="crop-grid">

                      {crops.length === 0
                        ? <p>No crop detected in answer</p>
                        : crops.map((crop,i)=>
                            <CropCard key={i} crop={crop}/>
                          )
                      }

                    </div>

                  </div>

                  {/* LLM JUDGE */}

                  {evaluation && (

                    <div className="evaluation">

                      <h4>LLM Judge</h4>

                      <div className="scores">

                        <ScoreCircle
                          score={evaluation.faithfulness}
                          label="Faithfulness"
                          color="#afff33"
                        />

                        <ScoreCircle
                          score={evaluation.relevance}
                          label="Relevance"
                          color="#22c55e"
                        />

                        <ScoreCircle
                          score={evaluation.hallucination}
                          label="Hallucination"
                          color="#ff3366"
                        />

                      </div>

                    </div>

                  )}

                </motion.div>

              ) : (

                <div className="empty">

                  <Leaf size={40}/>

                  <p>Upload soil report and ask a question.</p>

                </div>

              )}

            </AnimatePresence>

          </div>

        </div>

      </motion.div>

    </div>
  );
}

export default App;