(() => {
  const citySelect = document.querySelector('#city-select');
  if (!citySelect) return;
  const forecastCity = document.querySelector('#forecast-city');
  const form = document.querySelector('#forecast-form');
  const message = document.querySelector('#form-message');
  const resultCard = document.querySelector('#forecast-result');
  const colors = {Good:'#00a550',Satisfactory:'#66bb6a',Moderate:'#f5c400',Poor:'#ef8500','Very Poor':'#e53935',Severe:'#7e1724'};
  let aqiChart;
  let pollutantChart;

  const renderCharts = async () => {
    if (!citySelect.value || !window.Chart) return;
    Chart.defaults.color='#A9BCD0';
    Chart.defaults.borderColor='rgba(244,248,251,.1)';
    Chart.defaults.font.family='Manrope, sans-serif';
    const response = await fetch(`/api/series?city=${encodeURIComponent(citySelect.value)}`);
    const data = await response.json();
    if (!data.available) return;
    document.querySelector('#aqi-empty').hidden = true;
    document.querySelector('#pollutant-empty').hidden = true;
    if (aqiChart) aqiChart.destroy();
    aqiChart = new Chart(document.querySelector('#aqi-chart'), {
      type:'line',
      data:{labels:data.dates,datasets:[{label:'AQI',data:data.aqi,borderColor:'#2DD4BF',backgroundColor:'rgba(45,212,191,.14)',fill:true,tension:.28,pointRadius:0,pointHoverRadius:4,spanGaps:false}]},
      options:{responsive:true,maintainAspectRatio:false,interaction:{intersect:false,mode:'index'},plugins:{legend:{display:false},tooltip:{backgroundColor:'rgba(7,20,38,.96)',titleColor:'#F4F8FB',bodyColor:'#A9BCD0',borderColor:'rgba(244,248,251,.16)',borderWidth:1,callbacks:{afterLabel:(context)=>data.buckets[context.dataIndex]||'Category unavailable'}}},scales:{x:{ticks:{maxTicksLimit:7,color:'#A9BCD0',font:{size:9}},grid:{display:false}},y:{beginAtZero:true,ticks:{color:'#A9BCD0',font:{size:9}},grid:{color:'rgba(244,248,251,.09)'}}}}
    });
    if (pollutantChart) pollutantChart.destroy();
    const palette=['#2DD4BF','#7DD3FC','#FFC857','#8FB7CF','#6DB5A8','#B4C7D9'];
    pollutantChart = new Chart(document.querySelector('#pollutant-chart'), {
      type:'line',
      data:{labels:data.dates,datasets:Object.entries(data.pollutants).map(([label,values],index)=>({label,data:values,borderColor:palette[index%palette.length],tension:.25,pointRadius:0,spanGaps:false}))},
      options:{responsive:true,maintainAspectRatio:false,interaction:{intersect:false,mode:'index'},plugins:{legend:{position:'bottom',labels:{boxWidth:8,usePointStyle:true,color:'#A9BCD0',font:{size:9}}},tooltip:{backgroundColor:'rgba(7,20,38,.96)',titleColor:'#F4F8FB',bodyColor:'#A9BCD0',borderColor:'rgba(244,248,251,.16)',borderWidth:1}},scales:{x:{ticks:{maxTicksLimit:6,color:'#A9BCD0',font:{size:9}},grid:{display:false}},y:{ticks:{color:'#A9BCD0',font:{size:9}},grid:{color:'rgba(244,248,251,.09)'}}}}
    });
  };

  const syncCity = () => {
    if (forecastCity) forecastCity.value = citySelect.value;
    renderCharts().catch(() => {
      document.querySelector('#aqi-empty').textContent = 'Could not load historical chart data.';
      document.querySelector('#pollutant-empty').textContent = 'Could not load historical chart data.';
    });
  };
  citySelect.addEventListener('change', syncCity);
  if (forecastCity) forecastCity.addEventListener('change', () => { if (citySelect.querySelector(`option[value="${CSS.escape(forecastCity.value)}"]`)) citySelect.value=forecastCity.value; syncCity(); });
  syncCity();

  form?.addEventListener('submit', async (event) => {
    event.preventDefault();
    message.textContent='';
    resultCard.hidden=true;
    const city=form.elements.city.value.trim();
    const date=form.elements.date.value;
    if (!city || !date) { message.textContent='Choose both a city and a reference date.'; return; }
    const button=form.querySelector('button[type="submit"]');
    button.disabled=true;
    button.setAttribute('aria-busy','true');
    try {
      const response=await fetch('/api/forecast',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({city,date})});
      const data=await response.json();
      if (!response.ok) throw new Error(data.error||'Forecast is unavailable.');
      document.querySelector('#result-city').textContent=data.city;
      const category=document.querySelector('#result-category');
      category.textContent=data.category;
      category.style.setProperty('--category-color',colors[data.category]||'#F4F8FB');
      document.querySelector('#result-date').textContent=`For the day after ${data.reference_date} · ${data.forecast_date}`;
      document.querySelector('#health-advice').textContent=data.health_advice;
      const probabilities=document.querySelector('#probabilities');
      probabilities.replaceChildren();
      data.probabilities.forEach(item=>{
        const row=document.createElement('div'); row.className='probability-row';
        const label=document.createElement('span'); label.textContent=item.category;
        const track=document.createElement('div'); track.className='probability-track';
        const fill=document.createElement('div'); fill.className='probability-fill'; fill.style.width=`${Math.max(0,Math.min(100,item.probability*100))}%`; fill.style.backgroundColor=colors[item.category]||'#19C3B1'; track.append(fill);
        const value=document.createElement('strong'); value.textContent=`${(item.probability*100).toFixed(1)}%`;
        row.append(label,track,value); probabilities.append(row);
      });
      resultCard.hidden=false;
    } catch (error) {
      message.textContent=error.message;
    } finally {
      button.disabled=false;
      button.removeAttribute('aria-busy');
    }
  });
})();
