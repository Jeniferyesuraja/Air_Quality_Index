document.addEventListener('DOMContentLoaded', () => {
  const search = document.querySelector('#city-search');
  const list = document.querySelector('#city-options');
  if (search && list && !list.children.length) {
    search.addEventListener('input', () => {
      search.setCustomValidity('');
    });
  }
});
